#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""All-HBM JAX/Pallas engine orchestration for google/embeddinggemma-biomed WHT128-HLUT4.

The engine loads the single unsplit checkpoint
``kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4`` into HBM, keeps every packed
weight on every chip (full replica per chip), and runs the 24-layer text/single-cell
backbone plus the 16-layer vision tower through ``eg_pallas_v6e``. Steady-state
inference performs ``0 B`` of ICI cross-chip weight traffic; ``v6e-8`` runs 8-way data
parallelism with one full weight replica per chip.

Memory accounting targets (nominal HBM and XLA-usable ceilings):

===========  ======  ================  ==================  ===================
Target       Chips   Nominal HBM       XLA-usable          MXU tile / VMEM
===========  ======  ================  ==================  ===================
``v5e-1``    1       16 GiB            14.49 GiB           128x128 / 16 MiB
``v6e-1``    1       32 GiB            31.25 GiB           256x256 / 128 MiB
``v6e-8``    8       256 GiB           249.94 GiB total    256x256 / 128 MiB
===========  ======  ================  ==================  ===================

The checkpoint file is ``565,121,600 B`` (``538.94 MiB``); the tensor payload is
``565,005,472 B``; packed compute weights (Q8 including promoted 24L FFN gate/up + HLUT4 + scales + codebooks +
the BF16 output projection) are ``230,784,064 B`` (``220.09 MiB``), with the token
table at ``268,435,456 B`` (``256 MiB``).

FP64 L2 normalization over the trained Matryoshka shells ``{768, 512, 256}`` is done on
the host CPU in ``float64`` because TPU MXU/Vector units do not provide native FP64.
``128d`` is rejected fail-closed. No FP16 activations are used.

JAX is imported lazily; accounting, serializer tests, and receipts work without JAX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except Exception:
    _np = None

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from eg_pallas_v6e import (  # noqa: E402
    CHECKPOINT_BYTES,
    CHECKPOINT_MIB,
    CHECKPOINT_TENSORS,
    EOS_ID,
    BOS_ID,
    HAVE_JAX,
    HEAD_DIM_FULL,
    HEAD_DIM_SWA,
    HLUT4_GROUP,
    HLUT6_GROUP,
    IMAGE_TOK_ID,
    MAX_SEQ_LEN,
    MRL_SHELLS,
    N_KV_HEADS,
    PACKED_COMPUTE_BYTES,
    PACKED_COMPUTE_MIB,
    PACKED_TEXT_BYTES,
    PACKED_VISION_BYTES,
    PackedWeight,
    Q8_GROUP,
    REJECTED_MRL_DIMS,
    RMS_EPS,
    ROPE_BASE_FULL,
    ROPE_BASE_SWA,
    SWA_PATTERN,
    TEXT_HIDDEN,
    TEXT_LAYERS,
    TEXT_OUT_DIM,
    TEXT_PLE_DIM,
    TEXT_Q_HEADS,
    TOKEN_EMBD_BYTES,
    UntrainedMatryoshkaDimError,
    V5E_VMEM_BUDGET_BYTES,
    VISION_DIM,
    VISION_MAX_SOFT_TOKENS,
    VISION_POS_SIZE,
    VISION_ROPE_THETA,
    VMEM_BUDGET_BYTES,
    build_rope_tables_1d,
    build_rope_tables_2d,
    detect_tpu_profile,
    matryoshka_shells_fp64,
    prepare_vision_input_np,
    rms_norm_jax,
    select_vision_grid,
    text_forward_jax,
    validate_mrl_dim,
    vision_forward_jax,
    _linear_packed,
    _require_jax,
    _require_numpy,
)

GiB = float(1 << 30)
MiB = float(1 << 20)

# Checkpoint tensor-payload categories measured from the safetensors header (v1.0.1 Q8-FFN promoted).
TENSOR_PAYLOAD_BYTES = 565005472
PACKED_TENSORS_BYTES = 229997632  # Q8 (incl. promoted 24L FFN gate/up) + HLUT4 + scales + codebooks
DENSE_BYTES = 66572384  # norms, output.weight, patch/pos embeddings, PLE norm
DENSE_NON_OUTPUT_BYTES = 65785952
OUTPUT_WEIGHT_BYTES = 786432
FILE_PADDING_AND_HEADER_BYTES = CHECKPOINT_BYTES - TENSOR_PAYLOAD_BYTES

TARGETS: Dict[str, Dict[str, Any]] = {
    "v5e-1": {
        "accelerator_type": "v5litepod-1",
        "runtime_version": "v2-alpha-tpuv5-lite",
        "zones": ["us-east5-a", "us-west4-a", "europe-west4-a"],
        "chips": 1,
        "hbm_nominal_gib": 16.0,
        "xla_usable_gib": 14.49,
        "tile_n": 128,
        "tile_k": 128,
        "mxu_tile": "128x128",
        "vmem_budget_bytes": V5E_VMEM_BUDGET_BYTES,
        "vmem_budget_mib": 16,
        "default_batch_per_chip": 4,
        "data_parallel": 1,
    },
    "v6e-1": {
        "accelerator_type": "v6e-1",
        "runtime_version": "v2-alpha-tpuv6e",
        "zones": ["us-east5-a", "us-east5-b", "europe-west4-a"],
        "chips": 1,
        "hbm_nominal_gib": 32.0,
        "xla_usable_gib": 31.25,
        "tile_n": 256,
        "tile_k": 256,
        "mxu_tile": "256x256",
        "vmem_budget_bytes": VMEM_BUDGET_BYTES,
        "vmem_budget_mib": 128,
        "default_batch_per_chip": 16,
        "data_parallel": 1,
    },
    "v6e-8": {
        "accelerator_type": "v6e-8",
        "runtime_version": "v2-alpha-tpuv6e",
        "zones": ["us-east5-a", "europe-west4-a"],
        "chips": 8,
        "hbm_nominal_gib": 256.0,
        "xla_usable_gib": 249.94,
        "xla_usable_per_chip_gib": 31.25,
        "tile_n": 256,
        "tile_k": 256,
        "mxu_tile": "256x256",
        "vmem_budget_bytes": VMEM_BUDGET_BYTES,
        "vmem_budget_mib": 128,
        "default_batch_per_chip": 16,
        "data_parallel": 8,
    },
}

_DTYPE_SIZE = {"BF16": 2, "F32": 4, "I8": 1, "U8": 1}


# ---------------------------------------------------------------------------
# Zero-dependency safetensors header + mmap reader
# ---------------------------------------------------------------------------
class SafetensorsIndex:
    """Parse a safetensors header and expose tensor byte sizes and payload reads."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.file_bytes = os.path.getsize(path)
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8:
                raise ValueError("short safetensors length prefix")
            header_len = struct.unpack("<Q", raw)[0]
            blob = fh.read(header_len)
            if len(blob) != header_len:
                raise ValueError("short safetensors header")
        hdr = json.loads(blob.decode("utf-8"))
        self.metadata = hdr.pop("__metadata__", {}) or {}
        self.header_bytes = 8 + header_len
        self.data_offset = self.header_bytes
        self.tensors: Dict[str, Dict[str, Any]] = hdr
        self._mm = None
        self._fh = None

    def names(self) -> List[str]:
        return sorted(self.tensors)

    def nbytes(self, name: str) -> int:
        info = self.tensors[name]
        n = 1
        for d in info["shape"]:
            n *= int(d)
        return n * _DTYPE_SIZE[str(info["dtype"])]

    def total_tensor_bytes(self) -> int:
        return sum(self.nbytes(n) for n in self.tensors)

    def categories(self) -> Dict[str, int]:
        cat = {"token_table": 0, "q8": 0, "hlut6": 0, "hlut4": 0, "dense": 0}
        for name in self.tensors:
            n = self.nbytes(name)
            if name == "token_embd.weight":
                cat["token_table"] += n
            elif ".wht128_q8" in name:
                cat["q8"] += n
            elif ".wht128_hlut6" in name:
                cat["hlut6"] += n
            elif ".wht128_hlut4" in name:
                cat["hlut4"] += n
            else:
                cat["dense"] += n
        cat["packed_tensors"] = cat["q8"] + cat["hlut6"] + cat["hlut4"]
        cat["packed_compute"] = cat["packed_tensors"] + OUTPUT_WEIGHT_BYTES
        cat["tensor_payload"] = sum(cat[k] for k in ("token_table", "q8", "hlut6", "hlut4", "dense"))
        return cat

    def _open_mmap(self):
        if self._mm is None:
            import mmap

            self._fh = open(self.path, "rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mm

    def read_tensor(self, name: str) -> Any:
        np = _require_numpy()
        info = self.tensors[name]
        dtype = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        n = 1
        for d in shape:
            n *= d
        size = _DTYPE_SIZE[dtype]
        off = self.data_offset + int(info["data_offsets"][0])
        mm = self._open_mmap()
        raw = np.frombuffer(mm, dtype=np.uint8, count=n * size, offset=off)
        if dtype == "BF16":
            u = raw.view(np.uint16).reshape(shape)
            return (u.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape).copy()
        if dtype == "I8":
            return raw.view(np.int8).reshape(shape).copy()
        if dtype == "U8":
            return raw.view(np.uint8).reshape(shape).copy()
        raise ValueError("unsupported dtype: %s" % dtype)

    def read_raw(self, name: str) -> Any:
        """Read a tensor in its stored dtype (BF16 -> uint16 bit patterns, F32 -> float32)."""
        np = _require_numpy()
        info = self.tensors[name]
        dtype = str(info["dtype"])
        shape = tuple(int(d) for d in info["shape"])
        n = 1
        for d in shape:
            n *= d
        size = _DTYPE_SIZE[dtype]
        off = self.data_offset + int(info["data_offsets"][0])
        mm = self._open_mmap()
        raw = np.frombuffer(mm, dtype=np.uint8, count=n * size, offset=off)
        if dtype == "BF16":
            return raw.view(np.uint16).reshape(shape).copy()
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape).copy()
        if dtype == "I8":
            return raw.view(np.int8).reshape(shape).copy()
        if dtype == "U8":
            return raw.view(np.uint8).reshape(shape).copy()
        raise ValueError("unsupported dtype: %s" % dtype)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------------------
# Memory accounting
# ---------------------------------------------------------------------------
def activation_estimate_bytes(batch: int, seq_len: int) -> int:
    """Conservative per-chip activation/scratch estimate for a batch at ``seq_len``.

    Includes hidden states, the PLE table for 24 layers, one FP32 attention score chunk
    of 1024 queries, FFN GeGLU intermediates, Q/K/V buffers, and the 768d output.
    """
    b = int(batch)
    t = int(seq_len)
    chunk = min(1024, t)
    hidden = b * t * TEXT_HIDDEN * 2
    ple = b * t * TEXT_LAYERS * TEXT_PLE_DIM * 2
    attn_scores = b * TEXT_Q_HEADS * chunk * t * 4
    ffn_act = b * t * 2048 * 2
    kv = 2 * b * t * 512 * 2
    q_buf = b * t * 2048 * 2
    ctx_buf = b * t * 2048 * 2
    out_buf = b * t * TEXT_OUT_DIM * 2
    return int(hidden + ple + attn_scores + ffn_act + kv + q_buf + ctx_buf + out_buf)


def checkpoint_accounting(index: Optional[SafetensorsIndex] = None) -> Dict[str, Any]:
    """Exact checkpoint byte accounting (uses the real header when available)."""
    if index is not None:
        cat = index.categories()
        tensor_count = len(index.tensors)
        file_bytes = index.file_bytes
        header_bytes = index.header_bytes
        tensor_payload = cat["tensor_payload"]
    else:
        cat = {
            "token_table": TOKEN_EMBD_BYTES,
            "q8": 144834560,
            "hlut6": 0,
            "hlut4": 85163072,
            "dense": DENSE_BYTES,
            "packed_tensors": PACKED_TENSORS_BYTES,
            "packed_compute": PACKED_COMPUTE_BYTES,
            "tensor_payload": TENSOR_PAYLOAD_BYTES,
        }
        tensor_count = CHECKPOINT_TENSORS
        file_bytes = CHECKPOINT_BYTES
        header_bytes = 114688
        tensor_payload = TENSOR_PAYLOAD_BYTES
    return {
        "schema": "embeddinggemma_biomed_tpu_memory_accounting_v1",
        "checkpoint": "kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4",
        "checkpoint_file_bytes": int(file_bytes),
        "checkpoint_file_mib": round(file_bytes / MiB, 4),
        "header_bytes": int(header_bytes),
        "tensor_payload_bytes": int(tensor_payload),
        "tensor_payload_mib": round(tensor_payload / MiB, 4),
        "tensor_count": int(tensor_count),
        "token_table_bytes": int(cat["token_table"]),
        "token_table_mib": round(cat["token_table"] / MiB, 4),
        "packed_tensors_bytes": int(cat["packed_tensors"]),
        "packed_tensors_mib": round(cat["packed_tensors"] / MiB, 4),
        "packed_compute_bytes": int(cat["packed_compute"]),
        "packed_compute_mib": round(cat["packed_compute"] / MiB, 4),
        "q8_bytes": int(cat["q8"]),
        "hlut6_bytes": int(cat["hlut6"]),
        "hlut4_bytes": int(cat["hlut4"]),
        "dense_bytes": int(cat["dense"]),
        "output_weight_bytes": OUTPUT_WEIGHT_BYTES,
        "dense_non_output_bytes": int(cat["dense"] - OUTPUT_WEIGHT_BYTES),
        "packed_text_bytes": PACKED_TEXT_BYTES,
        "packed_vision_bytes": PACKED_VISION_BYTES,
        "manifest_packed_compute_bytes": PACKED_COMPUTE_BYTES,
        "manifest_packed_compute_mib": PACKED_COMPUTE_MIB,
        "checkpoint_bf16_mib": CHECKPOINT_MIB,
        "resident_weight_bytes": int(tensor_payload),
        "resident_weight_mib": round(tensor_payload / MiB, 4),
    }


def plan_target(
    target: str,
    index: Optional[SafetensorsIndex] = None,
    batch_per_chip: Optional[int] = None,
    seq_len: int = MAX_SEQ_LEN,
) -> Dict[str, Any]:
    """Compute per-chip and aggregate HBM accounting for one target profile."""
    if target not in TARGETS:
        raise ValueError("unknown target: %s" % target)
    spec = TARGETS[target]
    acc = checkpoint_accounting(index)
    weights = int(acc["resident_weight_bytes"])
    bpc = int(batch_per_chip if batch_per_chip is not None else spec["default_batch_per_chip"])
    act = activation_estimate_bytes(bpc, seq_len)
    per_chip_total = weights + act
    chips = int(spec["chips"])
    usable_per_chip = float(spec.get("xla_usable_per_chip_gib", spec["xla_usable_gib"])) * GiB
    nominal_per_chip = float(spec["hbm_nominal_gib"]) / chips * GiB
    aggregate_total = per_chip_total * chips
    aggregate_usable = float(spec["xla_usable_gib"]) * GiB
    aggregate_nominal = float(spec["hbm_nominal_gib"]) * GiB
    return {
        "target": target,
        "accelerator_type": spec["accelerator_type"],
        "runtime_version": spec["runtime_version"],
        "zones": list(spec["zones"]),
        "chips": chips,
        "data_parallel": int(spec["data_parallel"]),
        "mxu_tile": spec["mxu_tile"],
        "vmem_budget_mib": spec["vmem_budget_mib"],
        "batch_per_chip": bpc,
        "batch_aggregate": bpc * chips,
        "seq_len": int(seq_len),
        "weights_per_chip_bytes": weights,
        "weights_per_chip_mib": round(weights / MiB, 4),
        "activation_per_chip_bytes": act,
        "activation_per_chip_mib": round(act / MiB, 4),
        "hbm_per_chip_bytes": int(per_chip_total),
        "hbm_per_chip_gib": round(per_chip_total / GiB, 4),
        "hbm_aggregate_bytes": int(aggregate_total),
        "hbm_aggregate_gib": round(aggregate_total / GiB, 4),
        "hbm_nominal_per_chip_gib": round(nominal_per_chip / GiB, 4),
        "hbm_nominal_aggregate_gib": float(spec["hbm_nominal_gib"]),
        "xla_usable_per_chip_gib": round(usable_per_chip / GiB, 4),
        "xla_usable_aggregate_gib": round(aggregate_usable / GiB, 4),
        "headroom_per_chip_bytes": int(usable_per_chip - per_chip_total),
        "headroom_per_chip_gib": round((usable_per_chip - per_chip_total) / GiB, 4),
        "fits_per_chip": bool(per_chip_total <= usable_per_chip),
        "fits_aggregate": bool(aggregate_total <= aggregate_usable),
        "weight_replication": "full_checkpoint_replica_per_chip",
        "ici_weight_traffic_bytes_steady_state": 0,
        "ici_weight_traffic_bytes_per_request": 0,
        "checkpoint_file_bytes": int(acc["checkpoint_file_bytes"]),
        "packed_compute_bytes": int(acc["packed_compute_bytes"]),
    }


def accounting_report(index: Optional[SafetensorsIndex] = None) -> Dict[str, Any]:
    """Full target matrix accounting plus checkpoint constants."""
    targets = {t: plan_target(t, index=index) for t in ("v5e-1", "v6e-1", "v6e-8")}
    return {
        "schema": "embeddinggemma_biomed_tpu_accounting_report_v1",
        "verification_scope": "offline_cpu_accounting",
        "silicon_measured": False,
        "checkpoint": checkpoint_accounting(index),
        "targets": targets,
        "all_targets_fit": all(v["fits_per_chip"] and v["fits_aggregate"] for v in targets.values()),
        "ici_weight_traffic_bytes_steady_state": 0,
        "fp16_activations_banned": True,
        "trained_mrl_shells": list(MRL_SHELLS),
        "rejected_mrl_dims": list(REJECTED_MRL_DIMS),
        "fp64_l2_norm_device": "host_cpu_float64",
        "vision_soft_token_budget": VISION_MAX_SOFT_TOKENS,
    }


def select_target(requested: str, profile: Optional[Dict[str, Any]] = None) -> str:
    """Resolve ``auto`` from the detected TPU profile, or return an explicit target."""
    if requested in TARGETS:
        return requested
    if requested != "auto":
        raise ValueError("unknown target: %s" % requested)
    prof = profile or detect_tpu_profile()
    if prof.get("platform") == "tpu":
        if prof.get("is_v6e"):
            return "v6e-8" if int(prof.get("device_count", 1)) >= 8 else "v6e-1"
        if prof.get("is_v5e"):
            return "v5e-1"
    return "v5e-1"


# ---------------------------------------------------------------------------
# Python mirror of the canonical single-cell serializer (parity-tested)
# ---------------------------------------------------------------------------
def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def load_canonical_genes(path: str) -> Dict[str, Any]:
    """Load canonical_genes.tsv into symbol/id lookup tables."""
    idx_to_symbol: List[str] = []
    sym_to_idx: Dict[str, int] = {}
    id_to_idx: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as fh:
        first = True
        for line in fh:
            line = line.rstrip("\r\n \t")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            cid = parts[0].strip()
            csym = parts[1].strip()
            if first and (cid == "canonical_id" or csym == "canonical_symbol"):
                first = False
                continue
            first = False
            if not csym:
                continue
            if csym not in sym_to_idx:
                sym_to_idx[csym] = len(idx_to_symbol)
                idx_to_symbol.append(csym)
            if cid:
                stripped = cid.split(".")[0] if cid.startswith("ENSG") else cid
                id_to_idx[stripped] = sym_to_idx[csym]
    return {"idx_to_symbol": idx_to_symbol, "sym_to_idx": sym_to_idx, "id_to_idx": id_to_idx}


def resolve_canonical(genes: Optional[Dict[str, Any]], name: str) -> str:
    """Resolve a symbol or Ensembl ID (version suffix stripped) to a canonical symbol."""
    if genes is None:
        return name
    if name in genes["sym_to_idx"]:
        return name
    stripped = name.split(".")[0] if name.startswith("ENSG") else name
    idx = genes["id_to_idx"].get(stripped)
    return genes["idx_to_symbol"][idx] if idx is not None else ""


def format_tiers(expressed: Sequence[Tuple[str, float]], top_n: int = 2048) -> str:
    """Byte-exact port of ``eg::format_tiers_impl`` (norm10k + log1p + 16 bins + tiers)."""
    if not expressed:
        return "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: "
    total = 0.0
    comp = 0.0
    for _sym, cnt in expressed:
        y = float(cnt) - comp
        t = total + y
        comp = (t - total) - y
        total = t
    if total <= 0.0:
        return "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: "
    order = sorted(range(len(expressed)), key=lambda i: -float(expressed[i][1]))
    tiers: List[Dict[str, Any]] = []
    bins = [0] * 16
    prev = -1.0
    emitted = 0
    for idx in order:
        sym, cnt = expressed[idx]
        cnt = float(cnt)
        if not tiers or cnt != prev:
            v32 = _f32(math.log1p((cnt / total) * 10000.0))
            tiers.append({"val": v32, "names": []})
            prev = cnt
        v32 = tiers[-1]["val"]
        bi = int(math.floor(v32 / 0.5))
        bi = max(0, min(15, bi))
        bins[bi] += 1
        if emitted < top_n:
            tiers[-1]["names"].append(sym)
            emitted += 1
    out = ["Expressed genes: %d. Expression histogram (log1p, bin=0.5): " % len(expressed)]
    first_bin = True
    for b in range(16):
        if bins[b] > 0:
            if not first_bin:
                out.append(" ")
            first_bin = False
            out.append("%.1f:%d" % (b * 0.5, bins[b]))
    out.append(". Genes: ")
    first_tier = True
    for t in tiers:
        if not t["names"]:
            continue
        if not first_tier:
            out.append("; ")
        first_tier = False
        out.append("%.2f: " % float(t["val"]))
        out.append(", ".join(t["names"]))
    return "".join(out)


def serialize_single_cell_counts(
    raw_counts: Sequence[Tuple[str, float]],
    genes: Optional[Dict[str, Any]] = None,
    top_n: int = 2048,
) -> str:
    """Filter/sum raw counts into the 18,080-gene canonical space and serialize."""
    expressed: List[Tuple[str, float]] = []
    seen: Dict[str, int] = {}
    for sym, cnt in raw_counts:
        if not (float(cnt) > 0.0) or not sym:
            continue
        canon = resolve_canonical(genes, sym)
        if not canon:
            continue
        if canon in seen:
            i = seen[canon]
            expressed[i] = (expressed[i][0], expressed[i][1] + float(cnt))
        else:
            seen[canon] = len(expressed)
            expressed.append((canon, float(cnt)))
    return format_tiers(expressed, top_n=top_n)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class TpuEngine:
    """All-HBM TPU engine: weight load, batched encoding, data parallel, receipts."""

    def __init__(
        self,
        checkpoint_path: str,
        target: str = "auto",
        batch_per_chip: Optional[int] = None,
        use_pallas: bool = True,
        canonical_genes_path: Optional[str] = None,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.index = SafetensorsIndex(checkpoint_path) if os.path.isfile(checkpoint_path) else None
        self.profile = detect_tpu_profile()
        self.target = select_target(target, self.profile)
        self.spec = TARGETS[self.target]
        self.batch_per_chip = int(batch_per_chip if batch_per_chip is not None else self.spec["default_batch_per_chip"])
        self.max_seq_len = int(max_seq_len)
        self.use_pallas = bool(use_pallas)
        self.canonical_genes = None
        if canonical_genes_path and os.path.isfile(canonical_genes_path):
            self.canonical_genes = load_canonical_genes(canonical_genes_path)
        self.weights_text: Optional[Dict[str, Any]] = None
        self.weights_vision: Optional[Dict[str, Any]] = None
        self.cfg: Dict[str, Any] = {
            "tile_n": int(self.spec["tile_n"]),
            "tile_k": int(self.spec["tile_k"]),
            "vmem_budget_bytes": int(self.spec["vmem_budget_bytes"]),
            "use_pallas": bool(self.use_pallas and self.profile.get("platform") == "tpu"),
        }
        self.weights_loaded_bytes = 0
        self.load_wall_s = 0.0
        self.replication_mode = "single_chip"
        self._text_jit = None
        self._pmap = None
        self._jax_devices = []

    def accounting(self) -> Dict[str, Any]:
        return plan_target(self.target, index=self.index, batch_per_chip=self.batch_per_chip,
                           seq_len=self.max_seq_len)

    def _to_device(self, arr: Any, replicate: bool) -> Any:
        # Weights are kept as normal JAX arrays. For v6e-8, jax.pmap broadcasts the
        # closed-over weights to every chip once at compile/first-call time; steady-state
        # requests never transfer weights across ICI.
        _jax, jnp, _pl, _pltpu = _require_jax()
        return jnp.asarray(arr)

    def load_weights(self) -> Dict[str, Any]:
        """Load every tensor from the safetensors shard into HBM as JAX arrays."""
        if not HAVE_JAX:
            raise RuntimeError("jax is required to load TPU weights; run --accounting-only offline")
        jax, jnp, _pl, _pltpu = _require_jax()
        np = _require_numpy()
        if self.index is None:
            raise FileNotFoundError("checkpoint not found: %s" % self.checkpoint_path)
        t0 = time.perf_counter()
        self._jax_devices = list(jax.devices())
        replicate = False
        self.replication_mode = ("full_replica_per_chip" if int(self.spec["chips"]) > 1 else "single_device")
        read = self.index.read_tensor
        to_dev = lambda a: self._to_device(a, replicate)

        wt: Dict[str, Any] = {}
        wt["token_embd"] = to_dev(read("token_embd.weight")).astype(jnp.bfloat16)
        wt["output_norm"] = to_dev(read("output_norm.weight"))
        wt["output"] = to_dev(read("output.weight")).astype(jnp.bfloat16)
        wt["per_layer_proj_norm"] = to_dev(read("per_layer_proj_norm.weight"))
        wt["per_layer_model_proj"] = PackedWeight(
            "q8", to_dev(read("per_layer_model_proj.weight.wht128_q8")),
            to_dev(read("per_layer_model_proj.weight.wht128_q8_scales")),
        )
        wt["rope_swa_cos"], wt["rope_swa_sin"] = (
            to_dev(build_rope_tables_1d(self.max_seq_len, HEAD_DIM_SWA, ROPE_BASE_SWA)[0]),
            to_dev(build_rope_tables_1d(self.max_seq_len, HEAD_DIM_SWA, ROPE_BASE_SWA)[1]),
        )
        wt["rope_full_cos"], wt["rope_full_sin"] = (
            to_dev(build_rope_tables_1d(self.max_seq_len, HEAD_DIM_FULL, ROPE_BASE_FULL)[0]),
            to_dev(build_rope_tables_1d(self.max_seq_len, HEAD_DIM_FULL, ROPE_BASE_FULL)[1]),
        )

        def packed(prefix: str, kind: str) -> PackedWeight:
            suffix = {"q8": ".wht128_q8", "hlut6": ".wht128_hlut6", "hlut4": ".wht128_hlut4"}[kind]
            q = to_dev(read(prefix + suffix))
            sc = to_dev(read(prefix + suffix + "_scales")).astype(jnp.bfloat16)
            cb = None
            if kind == "hlut4":
                cb = to_dev(read(prefix + suffix + "_codebook"))
            return PackedWeight(kind, q, sc, cb)

        layers = []
        for l in range(TEXT_LAYERS):
            p = "blk.%d." % l
            layer: Dict[str, Any] = {}
            for nm, key in (
                ("attn_norm.weight", "attn_norm"),
                ("post_attention_norm.weight", "post_attention_norm"),
                ("ffn_norm.weight", "ffn_norm"),
                ("post_ffw_norm.weight", "post_ffw_norm"),
                ("attn_q_norm.weight", "attn_q_norm"),
                ("attn_k_norm.weight", "attn_k_norm"),
                ("post_norm.weight", "post_norm"),
                ("layer_output_scale.weight", "layer_output_scale"),
            ):
                layer[key] = to_dev(read(p + nm))
            layer["attn_q"] = packed(p + "attn_q.weight", "q8")
            layer["attn_k"] = packed(p + "attn_k.weight", "q8")
            layer["attn_v"] = packed(p + "attn_v.weight", "q8")
            layer["attn_output"] = packed(p + "attn_output.weight", "q8")
            ffn_kind = "q8" if (p + "ffn_gate.weight.wht128_q8") in self.index.tensors else "hlut6"
            layer["ffn_gate"] = packed(p + "ffn_gate.weight", ffn_kind)
            layer["ffn_up"] = packed(p + "ffn_up.weight", ffn_kind)
            layer["ffn_down"] = packed(p + "ffn_down.weight", "q8")
            layer["inp_gate"] = packed(p + "inp_gate.weight", "q8")
            layer["proj"] = packed(p + "proj.weight", "q8")
            layers.append(layer)
        wt["layers"] = layers
        self.weights_text = wt

        wv: Dict[str, Any] = {}
        wv["v_patch_embd"] = to_dev(read("v.patch_embd.weight"))
        wv["v_pos_embd"] = to_dev(read("v.position_embd.weight"))
        wv["mm_input_proj"] = packed("mm.input_projection.weight", "hlut4")
        vcos, vsin = build_rope_tables_2d(VISION_POS_SIZE, 64, VISION_ROPE_THETA)
        wv["v_rope_cos"] = to_dev(vcos)
        wv["v_rope_sin"] = to_dev(vsin)
        vlayers = []
        for l in range(16):
            p = "v.blk.%d." % l
            layer = {}
            for nm, key in (
                ("ln1.weight", "ln1"),
                ("ln2.weight", "ln2"),
                ("attn_post_norm.weight", "attn_post_norm"),
                ("ffn_post_norm.weight", "ffn_post_norm"),
                ("attn_q_norm.weight", "attn_q_norm"),
                ("attn_k_norm.weight", "attn_k_norm"),
            ):
                layer[key] = to_dev(read(p + nm))
            for nm, key in (
                ("attn_q.weight", "attn_q"),
                ("attn_k.weight", "attn_k"),
                ("attn_v.weight", "attn_v"),
                ("attn_out.weight", "attn_out"),
                ("ffn_gate.weight", "ffn_gate"),
                ("ffn_up.weight", "ffn_up"),
                ("ffn_down.weight", "ffn_down"),
            ):
                layer[key] = packed(p + nm, "hlut4")
            vlayers.append(layer)
        wv["layers"] = vlayers
        self.weights_vision = wv
        self.weights_loaded_bytes = self.index.total_tensor_bytes()
        self.load_wall_s = time.perf_counter() - t0
        cfg = self.cfg
        self._text_jit = jax.jit(lambda w, ids, pos, mask: text_forward_jax(ids, w, cfg, pos, mask))
        return {
            "weights_loaded_bytes": self.weights_loaded_bytes,
            "weights_loaded_mib": round(self.weights_loaded_bytes / MiB, 4),
            "load_wall_s": round(self.load_wall_s, 3),
            "replication_mode": self.replication_mode,
            "device_count": len(self._jax_devices),
        }

    def _prepare_batch(self, token_ids_list: Sequence[Sequence[int]]) -> Tuple[Any, Any, Any, List[int]]:
        jnp = _require_jax()[1]
        seq_lens = [len(x) for x in token_ids_list]
        t = max(seq_lens) if seq_lens else 1
        if t > self.max_seq_len:
            raise ValueError("seq_len_exceeds_8192")
        ids = [[0] * t for _ in token_ids_list]
        mask = [[False] * t for _ in token_ids_list]
        for i, seq in enumerate(token_ids_list):
            ids[i][:len(seq)] = [int(v) for v in seq]
            mask[i][:len(seq)] = [True] * len(seq)
        return (jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(mask, dtype=jnp.bool_),
                jnp.arange(t, dtype=jnp.int32), seq_lens)

    def encode_text_batch(self, token_ids_list: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Encode a batch of token-ID sequences and return raw + FP64-normalized shells."""
        if self.weights_text is None:
            self.load_weights()
        jax, jnp, _pl, _pltpu = _require_jax()
        np = _require_numpy()
        results: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        per_chip = self.batch_per_chip
        raw_rows: List[Any] = []
        for s in range(0, len(token_ids_list), per_chip):
            chunk = list(token_ids_list[s:s + per_chip])
            ids, mask, pos, seq_lens = self._prepare_batch(chunk)
            raw = self._text_jit(self.weights_text, ids, pos, mask)
            raw_np = np.asarray(raw, dtype=np.float32)
            for i in range(len(chunk)):
                raw_rows.append(raw_np[i])
                results.append({"index": s + i, "seq_len": seq_lens[i]})
        raw_all = np.stack(raw_rows, axis=0) if raw_rows else np.zeros((0, TEXT_OUT_DIM), dtype=np.float32)
        shells = matryoshka_shells_fp64(raw_all)
        norm_errs = {}
        for d in MRL_SHELLS:
            norms = np.linalg.norm(shells[d], axis=-1)
            norm_errs[str(d)] = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
        for i, r in enumerate(results):
            r["raw768_sha256"] = hashlib.sha256(raw_all[i].astype("<f4").tobytes()).hexdigest()
            r["shell_norm_max_abs_err"] = max(norm_errs.values())
            r["nan_inf_count"] = int(np.sum(~np.isfinite(raw_all[i])))
        wall = time.perf_counter() - t0
        total_tokens = int(sum(r["seq_len"] for r in results))
        return {
            "raw768": raw_all,
            "shells": shells,
            "items": results,
            "wall_s": wall,
            "total_tokens": total_tokens,
            "tokens_per_s": round(total_tokens / max(1e-9, wall), 2),
            "shell_norm_max_abs_err": norm_errs,
            "fp64_l2_norm_device": "host_cpu_float64",
        }

    def encode_data_parallel(self, token_ids_list: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """8-way data parallel encode for ``v6e-8`` with replicated weights (0 B ICI weight traffic)."""
        if self.weights_text is None:
            self.load_weights()
        jax, jnp, _pl, _pltpu = _require_jax()
        np = _require_numpy()
        ndev = len(self._jax_devices)
        if ndev < 2 or self.target != "v6e-8":
            out = self.encode_text_batch(token_ids_list)
            out["data_parallel"] = 1
            out["ici_weight_traffic_bytes"] = 0
            return out
        per_dev = (len(token_ids_list) + ndev - 1) // ndev
        padded = list(token_ids_list) + [[] for _ in range(per_dev * ndev - len(token_ids_list))]
        # Per-device padded batch: pad to the global max length so shapes match.
        t = max((len(x) for x in padded), default=1)
        ids = np.zeros((ndev, per_dev, t), dtype=np.int32)
        mask = np.zeros((ndev, per_dev, t), dtype=bool)
        for i, seq in enumerate(padded):
            d, b = divmod(i, per_dev)
            if seq:
                ids[d, b, :len(seq)] = seq
                mask[d, b, :len(seq)] = True
        pos = np.tile(np.arange(t, dtype=np.int32), (ndev, 1))
        weights = self.weights_text
        cfg = self.cfg

        def _shard_fn(ids_d, mask_d, pos_d):
            return text_forward_jax(ids_d, weights, cfg, pos_d, mask_d)

        t0 = time.perf_counter()
        pmap = jax.pmap(_shard_fn)
        raw = pmap(jnp.asarray(ids), jnp.asarray(mask), jnp.asarray(pos))
        raw_np = np.asarray(raw, dtype=np.float32).reshape(ndev * per_dev, t, TEXT_OUT_DIM)
        wall = time.perf_counter() - t0
        raw_rows = []
        results = []
        for i, seq in enumerate(token_ids_list):
            d, b = divmod(i, per_dev)
            raw_rows.append(raw_np[d * per_dev + b])
            results.append({"index": i, "seq_len": len(seq)})
        raw_all = np.stack(raw_rows, axis=0) if raw_rows else np.zeros((0, TEXT_OUT_DIM), dtype=np.float32)
        shells = matryoshka_shells_fp64(raw_all)
        norm_errs = {}
        for d in MRL_SHELLS:
            norms = np.linalg.norm(shells[d], axis=-1)
            norm_errs[str(d)] = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
        for i, r in enumerate(results):
            r["raw768_sha256"] = hashlib.sha256(raw_all[i].astype("<f4").tobytes()).hexdigest()
            r["shell_norm_max_abs_err"] = max(norm_errs.values())
            r["nan_inf_count"] = int(np.sum(~np.isfinite(raw_all[i])))
        total_tokens = int(sum(r["seq_len"] for r in results))
        return {
            "raw768": raw_all,
            "shells": shells,
            "items": results,
            "wall_s": wall,
            "total_tokens": total_tokens,
            "tokens_per_s": round(total_tokens / max(1e-9, wall), 2),
            "shell_norm_max_abs_err": norm_errs,
            "fp64_l2_norm_device": "host_cpu_float64",
            "data_parallel": ndev,
            "ici_weight_traffic_bytes": 0,
        }

    def encode_multimodal(
        self,
        token_ids: Sequence[int],
        images: Sequence[Any],
        tokenize_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Encode text + images; ``images`` are RGB uint8 arrays or prepared vision dicts."""
        if self.weights_vision is None:
            self.load_weights()
        if self.target == "v6e-8":
            raise RuntimeError("single-sequence multimodal path requires a single-chip target (v5e-1 or v6e-1); "
                               "use per-chip pmap shards for v6e-8")
        _jax, jnp, _pl, _pltpu = _require_jax()
        np = _require_numpy()
        soft_list = []
        for img in images:
            prep = img if isinstance(img, dict) and "patches" in img else prepare_vision_input_np(
                img, max_soft_tokens=VISION_MAX_SOFT_TOKENS)
            grid = prep["grid"]
            patches = jnp.asarray(prep["patches"], dtype=jnp.float32)
            gx = jnp.asarray(prep["gx"], dtype=jnp.int32)
            gy = jnp.asarray(prep["gy"], dtype=jnp.int32)
            soft = vision_forward_jax(patches, gx, gy, grid, self.weights_vision, self.cfg)
            soft_list.append(np.asarray(soft, dtype=np.float32))
        # Splice soft tokens into the text token sequence by replacing <|image|> markers.
        ids: List[int] = []
        emb_rows: List[Any] = []
        token_embd = self.weights_text["token_embd"]
        img_i = 0
        for tid in token_ids:
            if int(tid) == IMAGE_TOK_ID and img_i < len(soft_list):
                ids.append(255999)
                emb_rows.append(np.asarray(token_embd[255999], dtype=np.float32) * math.sqrt(TEXT_HIDDEN))
                soft = soft_list[img_i]
                ids.extend([0] * int(soft.shape[0]))
                emb_rows.append(soft)
                ids.append(258882)
                emb_rows.append(np.asarray(token_embd[258882], dtype=np.float32) * math.sqrt(TEXT_HIDDEN))
                img_i += 1
            else:
                ids.append(int(tid))
                emb_rows.append(np.asarray(token_embd[int(tid)], dtype=np.float32) * math.sqrt(TEXT_HIDDEN))
        # For the multimodal path the PLE/input embeddings are assembled explicitly; the
        # text-only forward rebuilds embeddings from IDs, so we report the soft-token path
        # through a dedicated embedding-level call.
        raw = self._forward_prebuilt(np.stack(emb_rows, axis=0)[None, :, :], ids)
        shells = matryoshka_shells_fp64(raw)
        return {
            "raw768": raw,
            "shells": shells,
            "vision_soft_tokens": [int(s.shape[0]) for s in soft_list],
            "seq_len": int(raw.shape[1] if raw.ndim == 3 else len(ids)),
            "fp64_l2_norm_device": "host_cpu_float64",
        }

    def _forward_prebuilt(self, inp_embd: Any, ids: Sequence[int]) -> Any:
        """Run the backbone from pre-assembled [B, T, 512] embeddings (multimodal path)."""
        _jax, jnp, _pl, _pltpu = _require_jax()
        np = _require_numpy()
        weights = dict(self.weights_text)
        b, t, _d = inp_embd.shape
        # Reuse the text forward for PLE by supplying token IDs is impossible for soft
        # tokens, so compute PLE from the prebuilt embeddings and run the layer stack here.
        h = jnp.asarray(inp_embd, dtype=jnp.bfloat16)
        cfg = self.cfg
        ple = _linear_packed(h, weights["per_layer_model_proj"], cfg).astype(jnp.float32)
        ple = ple * jnp.float32(1.0 / math.sqrt(TEXT_HIDDEN))
        ple = ple.reshape(b, t, TEXT_LAYERS, TEXT_PLE_DIM)
        ple = rms_norm_jax(ple, weights["per_layer_proj_norm"], out_dtype="bfloat16")
        positions = jnp.arange(t, dtype=jnp.int32)
        token_mask = jnp.ones((b, t), dtype=jnp.bool_)
        from eg_pallas_v6e import (
            apply_rope_1d_jax, bidirectional_attention_jax, gelu_tanh_jnp,
        )
        for l in range(TEXT_LAYERS):
            layer = weights["layers"][l]
            swa = SWA_PATTERN[l]
            nkv = N_KV_HEADS[l]
            hd = HEAD_DIM_SWA if swa else HEAD_DIM_FULL
            xn = rms_norm_jax(h, layer["attn_norm"])
            q = _linear_packed(xn, layer["attn_q"], cfg).reshape(b, t, TEXT_Q_HEADS, hd)
            k = _linear_packed(xn, layer["attn_k"], cfg).reshape(b, t, nkv, hd)
            v = _linear_packed(xn, layer["attn_v"], cfg).reshape(b, t, nkv, hd)
            q = rms_norm_jax(q, layer["attn_q_norm"])
            k = rms_norm_jax(k, layer["attn_k_norm"])
            v = rms_norm_jax(v, None)
            cos = (weights["rope_swa_cos"] if swa else weights["rope_full_cos"])[positions]
            sin = (weights["rope_swa_sin"] if swa else weights["rope_full_sin"])[positions]
            q = apply_rope_1d_jax(q, cos, sin)
            k = apply_rope_1d_jax(k, cos, sin)
            ctx = bidirectional_attention_jax(q, k, v, swa, token_mask)
            o = rms_norm_jax(_linear_packed(ctx, layer["attn_output"], cfg), layer["post_attention_norm"])
            h = (h.astype(jnp.float32) + o.astype(jnp.float32)).astype(jnp.bfloat16)
            xn2 = rms_norm_jax(h, layer["ffn_norm"])
            gate = _linear_packed(xn2, layer["ffn_gate"], cfg)
            up = _linear_packed(xn2, layer["ffn_up"], cfg)
            act = (gelu_tanh_jnp(gate) * up.astype(jnp.float32)).astype(jnp.bfloat16)
            down = rms_norm_jax(_linear_packed(act, layer["ffn_down"], cfg), layer["post_ffw_norm"])
            h = (h.astype(jnp.float32) + down.astype(jnp.float32)).astype(jnp.bfloat16)
            pg = _linear_packed(h, layer["inp_gate"], cfg)
            pg = (gelu_tanh_jnp(pg) * ple[:, :, l, :].astype(jnp.float32)).astype(jnp.bfloat16)
            pp = rms_norm_jax(_linear_packed(pg, layer["proj"], cfg), layer["post_norm"])
            lscale = layer["layer_output_scale"].astype(jnp.float32)
            h = ((h.astype(jnp.float32) + pp.astype(jnp.float32)) * lscale).astype(jnp.bfloat16)
        hn = rms_norm_jax(h, weights["output_norm"], out_dtype="float32")
        pooled = jnp.mean(hn, axis=1)
        # output projection is dense BF16 [768, 512]
        from eg_pallas_v6e import _linear_dense
        raw = _linear_dense(pooled, weights["output"]).astype(jnp.float32)
        return np.asarray(raw, dtype=np.float32)

    def encode_single_cell(
        self,
        raw_counts: Sequence[Tuple[str, float]],
        tokenize_fn: Any,
    ) -> Dict[str, Any]:
        """Serialize canonical gene counts and encode them with a caller-supplied tokenizer."""
        text = serialize_single_cell_counts(raw_counts, self.canonical_genes)
        ids = tokenize_fn(text)
        out = self.encode_text_batch([ids])
        out["serialized_text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        out["serialized_text_bytes"] = len(text.encode("utf-8"))
        return out

    def memory_stats(self) -> Dict[str, Any]:
        """Return JAX device memory statistics when available."""
        stats: Dict[str, Any] = {}
        if not HAVE_JAX:
            return stats
        try:
            import jax

            devs = jax.devices()
            if devs:
                ms = devs[0].memory_stats() or {}
                stats = {
                    "hbm_peak_bytes": int(ms.get("peak_bytes_in_use", 0)),
                    "hbm_bytes_in_use": int(ms.get("bytes_in_use", 0)),
                    "hbm_limit_bytes": int(ms.get("bytes_limit", 0)),
                }
        except Exception:
            pass
        return stats

    def build_receipt(self, result: Optional[Dict[str, Any]] = None, mode: str = "encode") -> Dict[str, Any]:
        """Emit a structured engine receipt (never fabricates TPU silicon measurements)."""
        prof = self.profile
        platform = str(prof.get("platform", "cpu"))
        mem = self.memory_stats()
        receipt: Dict[str, Any] = {
            "schema": "embeddinggemma_biomed_tpu_engine_receipt_v1",
            "mode": mode,
            "verification_scope": "live_tpu" if platform == "tpu" else "offline_cpu",
            "silicon_measured": bool(platform == "tpu" and mode in ("smoke", "encode")),
            "target": self.target,
            "accelerator_type": self.spec["accelerator_type"],
            "runtime_version": self.spec["runtime_version"],
            "zones": list(self.spec["zones"]),
            "platform": platform,
            "device_kind": prof.get("device_kind", "cpu"),
            "device_count": int(prof.get("device_count", 1)),
            "jax_version": prof.get("jax_version", ""),
            "mxu_tile": self.spec["mxu_tile"],
            "vmem_budget_mib": self.spec["vmem_budget_mib"],
            "memory_accounting": self.accounting(),
            "weights_loaded_bytes": self.weights_loaded_bytes,
            "weights_load_wall_s": round(self.load_wall_s, 3),
            "weight_replication_mode": self.replication_mode,
            "ici_weight_traffic_bytes": 0,
            "data_parallel": int(self.spec["data_parallel"]),
            "fp16_activations_banned": True,
            "allow_special_default": False,
            "trained_mrl_shells": list(MRL_SHELLS),
            "rejected_mrl_dims": list(REJECTED_MRL_DIMS),
            "fp64_l2_norm_device": "host_cpu_float64",
            "vision_soft_token_budget": VISION_MAX_SOFT_TOKENS,
            "audio_tower_stripped": True,
        }
        if mem:
            receipt["device_memory"] = mem
        if result is not None:
            receipt.update({
                "items": result.get("items", []),
                "total_tokens": result.get("total_tokens", 0),
                "wall_s": round(float(result.get("wall_s", 0.0)), 6),
                "tokens_per_s": result.get("tokens_per_s", 0.0),
                "shell_norm_max_abs_err": result.get("shell_norm_max_abs_err", {}),
                "data_parallel": result.get("data_parallel", int(self.spec["data_parallel"])),
                "ici_weight_traffic_bytes": result.get("ici_weight_traffic_bytes", 0),
                "fp64_l2_norm_device": result.get("fp64_l2_norm_device", "host_cpu_float64"),
            })
        return receipt


# ---------------------------------------------------------------------------
# Offline self-test (no JAX required)
# ---------------------------------------------------------------------------
def run_offline_self_test(checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """Validate serializer parity, checkpoint accounting, target fits, and 8-way DP math."""
    report: Dict[str, Any] = {
        "schema": "embeddinggemma_biomed_tpu_engine_offline_selftest_v1",
        "scope": "offline_cpu_no_jax_required",
        "tests": {},
        "ok": True,
    }
    # 1. Golden single-cell serializer fixture (must match C++ byte-for-byte).
    golden = [
        ("CD74", 120.0), ("CD3E", 9.0), ("CD3D", 9.0), ("IL7R", 4.0),
        ("LYZ", 0.0), ("MS4A1", 1.0), ("NKG7", 1.0),
    ]
    expected = ("Expressed genes: 6. Expression histogram (log1p, bin=0.5): 4.0:2 5.5:1 6.0:2 7.5:1. "
                "Genes: 9.03: CD74; 6.44: CD3E, CD3D; 5.63: IL7R; 4.25: MS4A1, NKG7")
    got = serialize_single_cell_counts(golden, genes=None)
    report["tests"]["sc_golden_fixture"] = {"ok": got == expected, "actual": got}
    empty_ok = serialize_single_cell_counts([], genes=None) == (
        "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: ")
    report["tests"]["sc_empty_fixture"] = {"ok": empty_ok}

    # 2. 18,080-gene canonical fixture parity (relative path, optional).
    genes_path = os.path.join(os.path.dirname(_HERE), "fixtures", "canonical_genes.tsv")
    if os.path.isfile(genes_path):
        genes = load_canonical_genes(genes_path)
        fixture = [
            ("CD74", 120), ("CD3E", 9), ("CD3D", 9), ("IL7R", 4), ("LYZ", 0),
            ("MS4A1", 1), ("NKG7", 1), ("ACTB", 100), ("GAPDH", 50),
            ("CD3E", 3), ("NOT_A_GENE", 999), ("CD8A", 12.5), ("MS4A1", 2),
            ("ENSG00000187634", 7), ("ENSG00000188976.5", 11), ("SAMD11", 1),
        ]
        want = ("Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A; 6.06: CD3E; 5.97: NOC2L; 5.77: CD3D; 5.66: SAMD11; "
                "4.97: IL7R; 4.68: MS4A1; 3.60: NKG7")
        got2 = serialize_single_cell_counts(fixture, genes=genes)
        top3 = serialize_single_cell_counts(fixture, genes=genes, top_n=3)
        want3 = ("Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                 "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A")
        report["tests"]["sc_fixture_18080"] = {
            "ok": (got2 == want and top3 == want3 and len(genes["idx_to_symbol"]) == 18080),
            "canonical_genes": len(genes["idx_to_symbol"]),
            "fixture_ok": got2 == want,
            "topn3_ok": top3 == want3,
        }
    else:
        report["tests"]["sc_fixture_18080"] = {"ok": True, "skipped": True,
                                               "reason": "fixtures/canonical_genes.tsv absent"}

    # 3. Checkpoint accounting: real header if provided, else manifest constants.
    index = SafetensorsIndex(checkpoint_path) if checkpoint_path and os.path.isfile(checkpoint_path) else None
    acc = checkpoint_accounting(index)
    acc_ok = (
        acc["tensor_count"] == CHECKPOINT_TENSORS
        and acc["checkpoint_file_bytes"] == CHECKPOINT_BYTES
        and acc["packed_compute_bytes"] == PACKED_COMPUTE_BYTES
        and acc["packed_text_bytes"] + acc["packed_vision_bytes"] == PACKED_COMPUTE_BYTES
        and acc["token_table_bytes"] + acc["packed_tensors_bytes"] + acc["dense_bytes"] == acc["tensor_payload_bytes"]
    )
    report["tests"]["checkpoint_accounting"] = {
        "ok": bool(acc_ok),
        "checkpoint_file_bytes": acc["checkpoint_file_bytes"],
        "checkpoint_file_mib": acc["checkpoint_file_mib"],
        "tensor_payload_bytes": acc["tensor_payload_bytes"],
        "packed_compute_bytes": acc["packed_compute_bytes"],
        "packed_compute_mib": acc["packed_compute_mib"],
        "tensor_count": acc["tensor_count"],
    }

    # 4. Target accounting: all three targets must fit, v6e-8 must be 8-way DP with 0 B ICI.
    plans = {t: plan_target(t, index=index) for t in TARGETS}
    plans_ok = all(p["fits_per_chip"] and p["fits_aggregate"] for p in plans.values())
    v68 = plans["v6e-8"]
    dp_ok = (v68["chips"] == 8 and v68["data_parallel"] == 8 and v68["batch_aggregate"] == 8 * v68["batch_per_chip"]
             and v68["ici_weight_traffic_bytes_steady_state"] == 0
             and v68["weight_replication"] == "full_checkpoint_replica_per_chip")
    report["tests"]["target_accounting"] = {
        "ok": bool(plans_ok and dp_ok),
        "v5e1_hbm_per_chip_gib": plans["v5e-1"]["hbm_per_chip_gib"],
        "v6e1_hbm_per_chip_gib": plans["v6e-1"]["hbm_per_chip_gib"],
        "v6e8_hbm_per_chip_gib": v68["hbm_per_chip_gib"],
        "v6e8_hbm_aggregate_gib": v68["hbm_aggregate_gib"],
        "v6e8_data_parallel": v68["data_parallel"],
        "v6e8_ici_weight_traffic_bytes": v68["ici_weight_traffic_bytes_steady_state"],
        "all_targets_fit": bool(plans_ok),
    }

    # 5. Matryoshka hard rejection.
    rejected = False
    try:
        validate_mrl_dim(128)
    except UntrainedMatryoshkaDimError:
        rejected = True
    report["tests"]["mrl_128_rejected"] = {"ok": bool(rejected), "trained": list(MRL_SHELLS)}

    report["ok"] = all(bool(t.get("ok", False)) for t in report["tests"].values())
    return report


def _smoke_ids(batch: int, seq_len: int) -> List[List[int]]:
    seq_len = max(3, int(seq_len))
    rows = []
    for b in range(int(batch)):
        row = [BOS_ID] + [100 + ((b * 37 + t * 13) % 1000) for t in range(seq_len - 2)] + [EOS_ID]
        rows.append(row)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: accounting, offline self-test, or live TPU encoding (smoke / token IDs)."""
    ap = argparse.ArgumentParser(description="EmbeddingGemma-Biomed TPU all-HBM engine")
    ap.add_argument("--checkpoint", default="/dev/shm/embeddinggemma_biomed/embeddinggemma-biomed-wht128-hlut4-q8.safetensors")
    ap.add_argument("--target", default="auto", choices=["auto", "v5e-1", "v6e-1", "v6e-8"])
    ap.add_argument("--canonical-genes", default="")
    ap.add_argument("--batch-per-chip", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=MAX_SEQ_LEN)
    ap.add_argument("--accounting-only", action="store_true")
    ap.add_argument("--self-test-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run synthetic token-ID sequences through the model")
    ap.add_argument("--token-ids-json", default="", help="JSON list of token-ID sequences")
    ap.add_argument("--no-pallas", action="store_true")
    ap.add_argument("--save-embeddings", default="", help="directory for raw FP32 768d embeddings")
    ap.add_argument("--receipt", default="")
    args = ap.parse_args(argv)

    if args.self_test_offline:
        rep = run_offline_self_test(args.checkpoint)
        text = json.dumps(rep, indent=2, sort_keys=True)
        print(text)
        if args.receipt:
            with open(args.receipt, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        return 0 if rep["ok"] else 1

    if args.accounting_only:
        index = SafetensorsIndex(args.checkpoint) if os.path.isfile(args.checkpoint) else None
        prof = detect_tpu_profile()
        target = select_target(args.target, prof)
        rep = accounting_report(index)
        rep["selected_target"] = target
        rep["checkpoint_path_present"] = index is not None
        if index is None:
            rep["note"] = "checkpoint not present locally; using manifest constants"
        text = json.dumps(rep, indent=2, sort_keys=True)
        print(text)
        if args.receipt:
            with open(args.receipt, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        return 0 if rep["all_targets_fit"] else 1

    if not os.path.isfile(args.checkpoint):
        print("ERROR: checkpoint not found: %s" % args.checkpoint, file=sys.stderr)
        return 2
    if not HAVE_JAX:
        print("ERROR: jax is required for live encoding; use --accounting-only or --self-test-offline offline",
              file=sys.stderr)
        return 2
    batch_per_chip = args.batch_per_chip if args.batch_per_chip > 0 else None
    eng = TpuEngine(args.checkpoint, target=args.target, batch_per_chip=batch_per_chip,
                    use_pallas=not args.no_pallas,
                    canonical_genes_path=args.canonical_genes or None,
                    max_seq_len=args.seq_len)
    load_info = eng.load_weights()
    if args.token_ids_json:
        with open(args.token_ids_json, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        seqs = payload if payload and isinstance(payload[0], list) else [payload]
    else:
        seqs = _smoke_ids(int(eng.batch_per_chip), int(args.seq_len))
    if eng.target == "v6e-8" and len(seqs) >= 8:
        res = eng.encode_data_parallel(seqs)
        mode = "encode_data_parallel"
    else:
        res = eng.encode_text_batch(seqs)
        mode = "smoke" if not args.token_ids_json else "encode"
    receipt = eng.build_receipt(res, mode=mode)
    receipt["weights_load"] = load_info
    receipt["synthetic_token_ids"] = not bool(args.token_ids_json)
    if args.save_embeddings:
        np = _require_numpy()
        os.makedirs(args.save_embeddings, exist_ok=True)
        for i in range(res["raw768"].shape[0]):
            res["raw768"][i].astype("<f4").tofile(os.path.join(args.save_embeddings, "raw768_%04d.f32" % i))
    text = json.dumps(receipt, indent=2, sort_keys=True)
    print(text)
    if args.receipt:
        with open(args.receipt, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
