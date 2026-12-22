#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deep offline verification and receipt generator for the Track 2 TPU repository.

Runs actual local checks and writes ``receipts/offline_verification_receipt.json``.
The receipt is explicitly scoped to host CPU verification (plus an optional local
network stream receipt) and contains no TPU silicon measurements.

Checks
  * AST parse of every Python file and notebook JSON structure (tpu/tests/eg_ast_check.py);
  * C++17 serializer parity test binary (if built);
  * loopback frontend guard self-test (tpu/tests/eg_tpu_fe_selftest.py);
  * Pallas/NumPy offline self-test (WHT128, dequantization, MRL, 560 grid, VMEM);
  * engine offline self-test and real safetensors header accounting;
  * SHA-256/SHA-512 of the checkpoint, tensor count and packed compute byte totals;
  * optional GGUF-mirror parity for dequantized Q8, HLUT6, and HLUT4 sample matrices;
  * config/tpu_targets.json consistency with the engine TARGETS table;
  * SHA-256/SHA-512 of Track 2 source files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tpu"))

import numpy as np  # noqa: E402

from eg_pallas_v6e import (  # noqa: E402
    CHECKPOINT_BYTES,
    CHECKPOINT_TENSORS,
    PACKED_COMPUTE_BYTES,
    dequant_dense_np,
    run_offline_self_test as pallas_offline_selftest,
)
from eg_tpu_engine import (  # noqa: E402
    TARGETS,
    SafetensorsIndex,
    accounting_report,
    run_offline_self_test as engine_offline_selftest,
)


def sha_file(path: str, alg: str) -> str:
    h = hashlib.new(alg)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd, cwd=None, env=None, timeout=300):
    proc = subprocess.run(cmd, cwd=cwd or ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    out = proc.stdout.strip()
    try:
        data = json.loads(out[out.find("{"):]) if "{" in out else None
    except Exception:
        data = None
    return {"cmd": " ".join(os.path.basename(c) if os.path.isabs(c) else c for c in cmd),
            "returncode": proc.returncode, "json": data,
            "stderr_tail": proc.stderr.strip().splitlines()[-3:] if proc.stderr.strip() else []}


def parse_gguf(path: str, want):
    """Minimal GGUF v3 reader returning requested BF16/F32 tensors as float32 numpy arrays."""
    def rstr(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def skip_val(f, t):
        if t in (0, 1, 7):
            f.seek(1, 1)
        elif t in (2, 3):
            f.seek(2, 1)
        elif t in (4, 5, 6):
            f.seek(4, 1)
        elif t in (10, 11, 12):
            f.seek(8, 1)
        elif t == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n):
                skip_val(f, et)
        else:
            raise ValueError("gguf type %d" % t)

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", f.read(4))[0]
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        alignment = 32
        for _ in range(nkv):
            k = rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and t == 4:
                alignment = int(struct.unpack("<I", f.read(4))[0])
            else:
                skip_val(f, t)
        tensors = {}
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            dt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors[name] = {"ne": ne, "dtype": dt, "offset": off}
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        out = {}
        for name in want:
            info = tensors[name]
            n = 1
            for d in info["ne"]:
                n *= d
            f.seek(data_start + info["offset"])
            if info["dtype"] == 30:  # BF16
                u = np.frombuffer(f.read(n * 2), dtype=np.uint16)
                arr = (u.astype(np.uint32) << 16).view(np.float32)
            elif info["dtype"] == 0:  # F32
                arr = np.frombuffer(f.read(n * 4), dtype=np.float32).copy()
            else:
                continue
            if len(info["ne"]) == 2:
                arr = arr.reshape(info["ne"][1], info["ne"][0])
            out[name] = arr.astype(np.float32)
        return out


def cosine(a, b) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf)) + 1e-30
    return float(np.dot(af, bf) / denom)


def gguf_parity(index: SafetensorsIndex, gguf_text: str, gguf_mmproj: str):
    samples = [
        ("text_q8", "text", "blk.0.attn_q.weight", "q8", "blk.0.attn_q.weight", 0.999),
        ("text_q8_ffn_down", "text", "blk.0.ffn_down.weight", "q8", "blk.0.ffn_down.weight", 0.999),
        ("text_q8_ffn_gate", "text", "blk.0.ffn_gate.weight", "q8", "blk.0.ffn_gate.weight", 0.999),
        ("text_q8_ffn_up", "text", "blk.0.ffn_up.weight", "q8", "blk.0.ffn_up.weight", 0.999),
        ("vision_hlut4_attn_q", "mm", "v.blk.0.attn_q.weight", "hlut4", "v.blk.0.attn_q.weight", 0.98),
        ("vision_hlut4_ffn_gate", "mm", "v.blk.0.ffn_gate.weight", "hlut4", "v.blk.0.ffn_gate.weight", 0.98),
        ("mm_input_proj_hlut4", "mm", "mm.input_projection.weight", "hlut4", "mm.input_projection.weight", 0.98),
    ]
    want_text = [s[4] for s in samples if s[1] == "text"]
    want_mm = [s[4] for s in samples if s[1] == "mm"]
    orig_text = parse_gguf(gguf_text, want_text)
    orig_mm = parse_gguf(gguf_mmproj, want_mm)
    out = {}
    for label, which, prefix, kind, gname, threshold in samples:
        suffix = {"q8": ".wht128_q8", "hlut6": ".wht128_hlut6", "hlut4": ".wht128_hlut4"}[kind]
        q = index.read_raw(prefix + suffix)
        sc = index.read_raw(prefix + suffix + "_scales")
        cb = index.read_raw(prefix + suffix + "_codebook") if kind == "hlut4" else None
        dense = dequant_dense_np(kind, q, sc, cb)
        orig = (orig_text if which == "text" else orig_mm)[gname]
        if dense.shape != orig.shape:
            out[label] = {"ok": False, "reason": "shape_mismatch", "dense_shape": list(dense.shape),
                          "gguf_shape": list(orig.shape)}
            continue
        cos = cosine(dense, orig)
        out[label] = {"ok": bool(cos >= threshold), "cosine_vs_gguf_bf16": round(cos, 8),
                      "threshold": threshold, "shape": list(dense.shape), "format": kind}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--canonical-genes", default="fixtures/canonical_genes.tsv")
    ap.add_argument("--gguf-text", default="")
    ap.add_argument("--gguf-mmproj", default="")
    ap.add_argument("--hf-pull-receipt", default="")
    ap.add_argument("--receipt", default="receipts/offline_verification_receipt.json")
    args = ap.parse_args(argv)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.time()
    report = {
        "schema": "embeddinggemma_biomed_tpu_offline_verification_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_scope": "offline_cpu_plus_local_network_stream",
        "silicon_measured": False,
        "tpu_silicon_measurements": "none",
        "note": "Offline host-CPU checks only. No TPU silicon benchmark was executed. "
                "Live TPU receipts are produced only by an actual TPU run.",
        "checks": {},
        "errors": [],
    }

    # 1. AST / notebook / hygiene / zero-PII.
    r = run_json([sys.executable, "tpu/tests/eg_ast_check.py"], env=env)
    report["checks"]["ast_notebook_hygiene"] = {
        "ok": r["returncode"] == 0 and bool(r["json"] and r["json"].get("ok")),
        "python_files_parsed": (r["json"] or {}).get("python_files_parsed"),
        "notebooks": (r["json"] or {}).get("notebooks"),
        "errors": (r["json"] or {}).get("errors"),
    }

    # 2. C++17 serializer parity binary.
    bin_path = os.path.join(ROOT, "bin", "eg_sc_parity_test")
    if os.path.isfile(bin_path):
        cpp_json = "/dev/shm/eg_sc_parity_test_local.json"
        r = run_json([bin_path, "--canonical-genes", args.canonical_genes,
                      "--json-out", cpp_json], env=env)
        cpp_data = None
        if os.path.isfile(cpp_json):
            with open(cpp_json, "r", encoding="utf-8") as fh:
                cpp_data = json.load(fh)
        report["checks"]["cpp_serializer_parity"] = {
            "ok": r["returncode"] == 0 and bool(cpp_data and cpp_data.get("failures") == 0),
            "binary": "bin/eg_sc_parity_test",
            "result": cpp_data,
        }
    else:
        report["checks"]["cpp_serializer_parity"] = {"ok": True, "skipped": True,
                                                      "reason": "bin/eg_sc_parity_test not built"}

    # 3. FE guard self-test (unit + live loopback HTTP with mock backend).
    r = run_json([sys.executable, "tpu/tests/eg_tpu_fe_selftest.py"], env=env, timeout=180)
    tests = (r["json"] or {}).get("tests", {})
    report["checks"]["fe_guard_selftest"] = {
        "ok": r["returncode"] == 0 and bool(r["json"] and r["json"].get("ok")),
        "tests_passed": sum(1 for v in tests.values() if v.get("ok")),
        "tests_total": len(tests),
    }

    # 4. Pallas offline self-test.
    pallas = pallas_offline_selftest()
    report["checks"]["pallas_offline_selftest"] = {
        "ok": bool(pallas.get("ok")),
        "wht128_isometry": pallas["tests"]["wht128_isometry"],
        "q8_decode": pallas["tests"]["q8_decode"],
        "hlut6_decode": pallas["tests"]["hlut6_decode"],
        "hlut4_decode": pallas["tests"]["hlut4_decode"],
        "matryoshka_fp64": pallas["tests"]["matryoshka_fp64"],
        "vision_grid_560": pallas["tests"]["vision_grid_560"],
        "vmem_budget": pallas["tests"]["vmem_budget"],
    }

    # 5. Engine offline self-test + real checkpoint accounting.
    index = SafetensorsIndex(args.checkpoint)
    engine = engine_offline_selftest(args.checkpoint)
    acc = accounting_report(index)
    report["checks"]["engine_offline_selftest"] = {"ok": bool(engine.get("ok")), "tests": engine["tests"]}
    report["checks"]["engine_accounting"] = {
        "ok": bool(acc["all_targets_fit"]),
        "checkpoint": acc["checkpoint"],
        "targets": acc["targets"],
        "ici_weight_traffic_bytes_steady_state": acc["ici_weight_traffic_bytes_steady_state"],
    }

    # 6. Real checkpoint identity and byte accounting.
    ckpt_sha256 = sha_file(args.checkpoint, "sha256")
    ckpt_sha512 = sha_file(args.checkpoint, "sha512")
    file_bytes = os.path.getsize(args.checkpoint)
    cat = index.categories()
    identity_ok = (file_bytes == CHECKPOINT_BYTES and len(index.tensors) == CHECKPOINT_TENSORS
                   and ckpt_sha256 == "d403e9b02a472017fcfb5087cd7934192b2471cdaebb678e4e49392d6d0aad34"
                   and cat["packed_compute"] == PACKED_COMPUTE_BYTES)
    report["checks"]["checkpoint_identity"] = {
        "ok": bool(identity_ok),
        "checkpoint_file": "embeddinggemma-biomed-wht128-hlut4-q8.safetensors",
        "bytes": file_bytes,
        "tensors": len(index.tensors),
        "sha256": ckpt_sha256,
        "sha512": ckpt_sha512,
        "packed_compute_bytes": cat["packed_compute"],
        "packed_tensors_bytes": cat["packed_tensors"],
        "token_table_bytes": cat["token_table"],
        "dense_bytes": cat["dense"],
        "manifest_packed_compute_bytes": PACKED_COMPUTE_BYTES,
    }

    # 7. Config consistency with engine TARGETS.
    cfg_path = os.path.join(ROOT, "config", "tpu_targets.json")
    cfg_ok = False
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg_ok = True
        for name, spec in TARGETS.items():
            c = cfg.get("targets", {}).get(name, {})
            for key in ("accelerator_type", "runtime_version", "zones", "chips", "mxu_tile",
                        "vmem_budget_mib", "data_parallel", "default_batch_per_chip"):
                if c.get(key) != spec.get(key):
                    cfg_ok = False
                    report["errors"].append("config_mismatch:%s:%s" % (name, key))
    report["checks"]["config_consistency"] = {"ok": bool(cfg_ok), "config": "config/tpu_targets.json"}

    # 8. Optional GGUF mirror parity for dequantized sample matrices.
    if args.gguf_text and args.gguf_mmproj and os.path.isfile(args.gguf_text) and os.path.isfile(args.gguf_mmproj):
        gp = gguf_parity(index, args.gguf_text, args.gguf_mmproj)
        report["checks"]["gguf_dequant_parity"] = {
            "ok": all(v.get("ok") for v in gp.values()),
            "note": "Cosine between inverse-WHT128 dequantized checkpoint weights and the upstream GGUF BF16 mirrors.",
            "samples": gp,
        }
    else:
        report["checks"]["gguf_dequant_parity"] = {"ok": True, "skipped": True,
                                                    "reason": "GGUF mirrors not supplied"}

    # 9. Local network stream receipt (not TPU silicon; optional).
    if args.hf_pull_receipt and os.path.isfile(args.hf_pull_receipt):
        with open(args.hf_pull_receipt, "r", encoding="utf-8") as fh:
            hf = json.load(fh)
        keys = ("bytes", "ranges", "sha256", "sha256_match", "size_match", "failed_ranges",
                "hf_cache_dir_created", "hf_hub_disable_telemetry", "elapsed_s", "throughput_mib_s")
        report["checks"]["hf_pull_local_stream"] = {
            "ok": bool(hf.get("sha256_match") and hf.get("hf_cache_dir_created") is False
                       and hf.get("hf_hub_disable_telemetry") is True and hf.get("failed_ranges") == 0),
            "scope": "local_network_stream_not_tpu",
            "receipt": {k: hf.get(k) for k in keys},
        }
    else:
        report["checks"]["hf_pull_local_stream"] = {"ok": True, "skipped": True,
                                                     "reason": "HF pull receipt not supplied"}

    # 10. Source file hashes (relative paths only).
    hash_files = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "bin", "bin_net", "build")]
        for fn in files:
            rel = os.path.relpath(os.path.join(base, fn), ROOT)
            if rel in ("fixtures/canonical_genes.tsv",) or rel.startswith("receipts/"):
                continue
            if rel.endswith((".py", ".cpp", ".hpp", ".sh", ".ipynb", ".json", ".md", ".cff")) or rel in (
                    "Makefile", "NOTICE", "LICENSE", "HAI_DEF_TERMS.md", ".gitignore"):
                hash_files.append(rel)
    file_hashes = {}
    for rel in sorted(hash_files):
        p = os.path.join(ROOT, rel)
        file_hashes[rel] = {"sha256": sha_file(p, "sha256"), "sha512": sha_file(p, "sha512"),
                            "bytes": os.path.getsize(p)}
    report["source_file_hashes"] = file_hashes

    report["all_ok"] = all(bool(c.get("ok")) for c in report["checks"].values()) and not report["errors"]
    report["elapsed_s"] = round(time.time() - t0, 3)

    out_path = args.receipt if os.path.isabs(args.receipt) else os.path.join(ROOT, args.receipt)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps({
        "receipt": os.path.relpath(out_path, ROOT),
        "all_ok": report["all_ok"],
        "checks": {k: v.get("ok") for k, v in report["checks"].items()},
        "elapsed_s": report["elapsed_s"],
    }, indent=2, sort_keys=True))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
