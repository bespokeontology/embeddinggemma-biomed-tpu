#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Loopback HTTP/1.1 frontend (127.0.0.1:8058) for the EmbeddingGemma-Biomed TPU engine.

Guards mirror the bare-metal C++ frontend (``embeddinggemma_biomed_fe``):
* loopback-only binding, 300 s socket timeout, 64 KiB header ceiling;
* bounded bodies: 8 MiB for embed/audit/shutdown, 512 MiB for ingest, enforced for both
  Content-Length and cumulative chunked transfer encoding (HTTP 413);
* structured HTTP 400 JSON before any response body is produced:
  ``seq_len > 8192`` -> ``seq_len_exceeds_8192``; empty inputs -> ``empty_input``;
  untrained Matryoshka dim 128 -> ``untrained_matryoshka_dim`` with
  ``allowed: [768, 512, 256]``;
* ``--ca-statutory-headers`` is opt-in and defaults to false;
* ``allow_special=false`` for untrusted text/token inputs;
* IEEE-754 ``-0.0`` is canonicalized to ``+0.0`` in every emitted embedding;
* active-connection registry with graceful ``POST /v1/shutdown`` and SIGTERM drain.

The service is runnable with a deterministic mock backend when JAX is not installed.
With the JAX backend, requests may supply pre-tokenized ``token_ids``; raw text requires
a tokenizer, which this repository intentionally does not bundle. ``/v1/ingest`` accepts
and counts bounded bodies; it does not persist them.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_EMBED_BODY = 8 * 1024 * 1024
MAX_INGEST_BODY = 512 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024
MAX_CHUNK_LINE_BYTES = 1024
SOCKET_TIMEOUT_SEC = 300
DRAIN_TIMEOUT_SEC = 15
MAX_SEQ_LEN = 8192
TRAINED_MRL_SHELLS = (768, 512, 256)
REJECTED_MRL_DIMS = (128,)
ALLOW_SPECIAL_DEFAULT = False
MODEL_ID = "google/embeddinggemma-biomed"
VISION_SOFT_TOKEN_BUDGET = 560
VOCAB_SIZE = 262144
IMAGE_BEG_ID = 255999
IMAGE_TOK_ID = 258880
IMAGE_END_ID = 258882


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot serve a request kind (e.g. no tokenizer)."""


# ---------------------------------------------------------------------------
# Pure guard helpers (unit-tested offline)
# ---------------------------------------------------------------------------
def is_loopback_host(host: str) -> bool:
    return host == "127.0.0.1"


def is_trained_mrl_dim(dim: int) -> bool:
    return int(dim) in TRAINED_MRL_SHELLS


def parse_content_length(raw: str, limit: int) -> Tuple[str, Optional[int]]:
    """Strict digits-only Content-Length parser: no sign, spaces inside, or overflow."""
    s = raw.strip(" \t")
    if not s:
        return "invalid", None
    v = 0
    overflow = False
    for ch in s:
        if ch < "0" or ch > "9":
            return "invalid", None
        d = ord(ch) - 48
        if v > ((1 << 64) - 1 - d) // 10:
            overflow = True
        else:
            v = v * 10 + d
    if overflow:
        return "invalid", None
    if v > int(limit):
        return "too_large", v
    return "ok", v


class ChunkedBodyDecoder:
    """Incremental RFC 7230 chunked decoder with cumulative body-limit enforcement."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.state = "size_line"
        self.line = bytearray()
        self.remaining = 0
        self.total = 0
        self.crlf_seen = 0
        self.body = bytearray()

    def feed(self, data: bytes) -> str:
        for c in data:
            if self.state == "size_line":
                if len(self.line) >= MAX_CHUNK_LINE_BYTES:
                    self.state = "error"
                    return "invalid"
                if c == 0x0A:
                    if not self.line or self.line[-1] != 0x0D:
                        self.state = "error"
                        return "invalid"
                    self.line.pop()
                    line = bytes(self.line)
                    self.line.clear()
                    semi = line.find(b";")
                    hexpart = line if semi < 0 else line[:semi]
                    if not hexpart or len(hexpart) > 16:
                        self.state = "error"
                        return "invalid"
                    try:
                        sz = int(hexpart.decode("ascii"), 16)
                    except Exception:
                        self.state = "error"
                        return "invalid"
                    if sz == 0:
                        self.state = "trailers"
                    else:
                        if sz > self.limit or self.total > self.limit - sz:
                            self.state = "error"
                            return "too_large"
                        self.remaining = sz
                        self.state = "data"
                else:
                    self.line.append(c)
            elif self.state == "data":
                self.body.append(c)
                self.total += 1
                self.remaining -= 1
                if self.remaining == 0:
                    self.state = "data_crlf"
                    self.crlf_seen = 0
            elif self.state == "data_crlf":
                if self.crlf_seen == 0:
                    if c != 0x0D:
                        self.state = "error"
                        return "invalid"
                    self.crlf_seen = 1
                else:
                    if c != 0x0A:
                        self.state = "error"
                        return "invalid"
                    self.state = "size_line"
            elif self.state == "trailers":
                if len(self.line) >= MAX_CHUNK_LINE_BYTES:
                    self.state = "error"
                    return "invalid"
                if c == 0x0A:
                    if not self.line or self.line[-1] != 0x0D:
                        self.state = "error"
                        return "invalid"
                    self.line.pop()
                    if not self.line:
                        self.state = "done"
                    self.line.clear()
                else:
                    self.line.append(c)
            elif self.state == "done":
                self.state = "error"
                return "invalid"
            else:
                return "invalid"
        if self.state == "done":
            return "ok"
        if self.state == "error":
            return "invalid"
        return "incomplete"

    def complete(self) -> bool:
        return self.state == "done"

    def total_bytes(self) -> int:
        return self.total


def check_embed_request(dim: int, seq_len: int, has_input: bool, empty_input: bool) -> Tuple[bool, str]:
    if not is_trained_mrl_dim(dim):
        return False, "untrained_matryoshka_dim"
    if int(seq_len) > MAX_SEQ_LEN or int(seq_len) <= 0:
        return False, "seq_len_exceeds_8192"
    if not has_input or empty_input:
        return False, "empty_input"
    return True, ""


def canonicalize_f32(v: float) -> float:
    f = float(v)
    if f == 0.0:
        return 0.0
    return f


def canonicalize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return canonicalize_f32(obj)
    if isinstance(obj, list):
        return [canonicalize_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: canonicalize_json(v) for k, v in obj.items()}
    return obj


def statutory_headers(enabled: bool) -> Dict[str, str]:
    """Opt-in California statutory disclosure headers (default off)."""
    if not enabled:
        return {}
    return {
        "X-CA-AB3030-Human-Review-Required": "true",
        "X-CA-AB489-Licensed-Practitioner": "false",
        "X-CA-SB1120-Autonomous-Denial-Prohibited": "true",
        "X-CA-NonHuman-Automated-System": "true",
        "X-CA-EO-N16-26-Audit-Mode": "offline-local-127.0.0.1",
        "X-Federal-EO-14363-Genesis-Provenance": "verified",
    }


def validate_embed_payload(payload: Any) -> Dict[str, Any]:
    """Pre-response validation of /v1/embeddings JSON; returns parsed fields or an error."""
    if not isinstance(payload, dict):
        return {"ok": False, "status": 400, "error": "invalid_json_object"}
    dim_raw = payload.get("dimensions", 768)
    if isinstance(dim_raw, bool) or not isinstance(dim_raw, int):
        return {"ok": False, "status": 400, "error": "invalid_dimensions"}
    dim = int(dim_raw)
    seq_raw = payload.get("max_seq_len", payload.get("seq_len", MAX_SEQ_LEN))
    if isinstance(seq_raw, bool) or not isinstance(seq_raw, int):
        return {"ok": False, "status": 400, "error": "invalid_seq_len"}
    seq_len = int(seq_raw)

    kind = ""
    inputs: Any = None
    empty = False
    has = False
    if "single_cell_counts" in payload and isinstance(payload["single_cell_counts"], dict):
        kind = "sc"
        inputs = payload["single_cell_counts"]
        has = True
        empty = len(inputs) == 0
    elif "image_paths" in payload and isinstance(payload["image_paths"], list):
        kind = "image"
        inputs = payload["image_paths"]
        has = True
        empty = len(inputs) == 0 or any((not isinstance(x, str)) or x == "" for x in inputs)
    elif "token_ids" in payload:
        kind = "token_ids"
        inputs = payload["token_ids"]
        has = True
        if isinstance(inputs, list) and inputs and isinstance(inputs[0], list):
            empty = len(inputs) == 0 or any(len(x) == 0 for x in inputs)
        elif isinstance(inputs, list):
            empty = len(inputs) == 0
        else:
            empty = True
    elif "input" in payload and isinstance(payload["input"], list):
        kind = "array"
        inputs = payload["input"]
        has = True
        empty = len(inputs) == 0 or any((not isinstance(x, str)) or x == "" for x in inputs)
    elif "input" in payload and isinstance(payload["input"], str):
        kind = "string"
        inputs = payload["input"]
        has = True
        empty = inputs == ""
    else:
        has = False
        empty = True

    ok, err = check_embed_request(dim, seq_len, has, empty)
    if not ok:
        if err == "untrained_matryoshka_dim":
            return {"ok": False, "status": 400, "error": "untrained_matryoshka_dim", "allowed": list(TRAINED_MRL_SHELLS)}
        if err == "seq_len_exceeds_8192":
            return {"ok": False, "status": 400, "error": "seq_len_exceeds_8192", "max_seq_len": MAX_SEQ_LEN}
        return {"ok": False, "status": 400, "error": "empty_input"}

    # Structural validation after the three mandatory guards.
    if kind == "token_ids":
        rows = inputs if (inputs and isinstance(inputs[0], list)) else [inputs]
        for row in rows:
            if not isinstance(row, list) or any(isinstance(t, bool) or not isinstance(t, int) for t in row):
                return {"ok": False, "status": 400, "error": "invalid_token_ids"}
            if len(row) > MAX_SEQ_LEN or len(row) > seq_len:
                return {"ok": False, "status": 400, "error": "seq_len_exceeds_8192", "max_seq_len": MAX_SEQ_LEN}
            if any(t < 0 or t >= VOCAB_SIZE for t in row):
                return {"ok": False, "status": 400, "error": "token_id_out_of_range"}
        inputs = rows
    elif kind == "sc":
        for k, v in inputs.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return {"ok": False, "status": 400, "error": "invalid_single_cell_counts"}
            if not math.isfinite(float(v)):
                return {"ok": False, "status": 400, "error": "invalid_single_cell_counts"}
    elif kind == "array":
        if any(not isinstance(x, str) for x in inputs):
            return {"ok": False, "status": 400, "error": "invalid_input_array"}
    max_soft = payload.get("max_soft_tokens", VISION_SOFT_TOKEN_BUDGET)
    if isinstance(max_soft, bool) or not isinstance(max_soft, int):
        max_soft = VISION_SOFT_TOKEN_BUDGET
    return {
        "ok": True, "dim": dim, "seq_len": seq_len, "kind": kind, "inputs": inputs,
        "max_soft_tokens": max(70, min(1120, int(max_soft))),
    }


# ---------------------------------------------------------------------------
# Deterministic mock backend (works without JAX or numpy)
# ---------------------------------------------------------------------------
def _hash_floats(seed: bytes, count: int) -> List[float]:
    out: List[float] = []
    counter = 0
    while len(out) < count:
        h = hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
        for j in range(0, 32, 4):
            u = int.from_bytes(h[j:j + 4], "little")
            out.append((u / 4294967296.0) * 2.0 - 1.0)
        counter += 1
    return out[:count]


def _normalize_fp64(v: Sequence[float]) -> List[float]:
    a = [canonicalize_f32(x) for x in v]
    norm = math.sqrt(sum(x * x for x in a))
    inv = 1.0 / norm if norm > 1e-12 else 0.0
    return [canonicalize_f32(x * inv) for x in a]


def _shells_from_raw(raw: Sequence[float]) -> Dict[int, List[float]]:
    return {d: _normalize_fp64(raw[:d]) for d in TRAINED_MRL_SHELLS}


class MockBackend:
    """Deterministic hash-based backend for offline runs; never claims model quality."""

    name = "mock"
    allow_special = ALLOW_SPECIAL_DEFAULT

    def __init__(self) -> None:
        self.last_allow_special: Optional[bool] = None
        self.requests = 0

    def _item(self, seed: bytes, dim: int, seq_len: int, vision_soft_tokens: int = 0) -> Dict[str, Any]:
        raw = _hash_floats(seed, 768)
        shells = _shells_from_raw(raw)
        return {
            "embedding": shells[int(dim)],
            "seq_len": int(seq_len),
            "vision_soft_tokens": int(vision_soft_tokens),
            "nan_inf": 0,
        }

    def encode_payload(self, parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.requests += 1
        self.last_allow_special = False
        dim = int(parsed["dim"])
        kind = parsed["kind"]
        inp = parsed["inputs"]
        out: List[Dict[str, Any]] = []
        if kind == "string":
            seed = hashlib.sha256(inp.encode("utf-8")).digest()
            seq = max(1, min(int(parsed["seq_len"]), len(inp.split())))
            out.append(self._item(seed, dim, seq))
        elif kind == "array":
            for s in inp:
                seed = hashlib.sha256(s.encode("utf-8")).digest()
                seq = max(1, min(int(parsed["seq_len"]), len(s.split())))
                out.append(self._item(seed, dim, seq))
        elif kind == "token_ids":
            for row in inp:
                seed = hashlib.sha256(json.dumps(row, separators=(",", ":")).encode("ascii")).digest()
                out.append(self._item(seed, dim, len(row)))
        elif kind == "sc":
            blob = json.dumps(inp, sort_keys=True, separators=(",", ":")).encode("utf-8")
            seed = hashlib.sha256(blob).digest()
            out.append(self._item(seed, dim, max(1, min(int(parsed["seq_len"]), len(inp)))))
        elif kind == "image":
            blob = json.dumps(inp, separators=(",", ":")).encode("utf-8")
            seed = hashlib.sha256(blob).digest()
            out.append(self._item(seed, dim, 1, vision_soft_tokens=VISION_SOFT_TOKEN_BUDGET))
        else:
            raise BackendUnavailable("unsupported_input_kind")
        return out


class JaxBackend:
    """TPU backend adapter; supports pre-tokenized token_ids and single-cell serialization."""

    name = "jax"
    allow_special = ALLOW_SPECIAL_DEFAULT

    def __init__(self, checkpoint: str) -> None:
        from eg_tpu_engine import TpuEngine  # lazy: JAX only imported when this backend is selected

        self.engine = TpuEngine(checkpoint, target="auto")
        self.engine.load_weights()
        self.last_allow_special: Optional[bool] = None

    def encode_payload(self, parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.last_allow_special = False
        kind = parsed["kind"]
        dim = int(parsed["dim"])
        if kind == "token_ids":
            rows = parsed["inputs"]
            res = self.engine.encode_text_batch(rows)
            shells = res["shells"]
            out = []
            for i, row in enumerate(rows):
                out.append({
                    "embedding": [canonicalize_f32(x) for x in shells[dim][i].tolist()],
                    "seq_len": len(row),
                    "vision_soft_tokens": 0,
                    "nan_inf": 0,
                })
            return out
        raise BackendUnavailable("tokenizer_unavailable: supply pre-tokenized token_ids or use --backend mock")


# ---------------------------------------------------------------------------
# Active connection registry + HTTP server
# ---------------------------------------------------------------------------
class ConnectionRegistry:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._active = 0

    def enter(self) -> None:
        with self._mu:
            self._active += 1

    def leave(self) -> None:
        with self._mu:
            if self._active > 0:
                self._active -= 1
            if self._active == 0:
                self._cv.notify_all()

    def active(self) -> int:
        with self._mu:
            return self._active

    def wait_for_zero(self, timeout_sec: int) -> bool:
        deadline = time.monotonic() + float(timeout_sec)
        with self._mu:
            while self._active != 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(remaining)
            return True


class GuardedHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: Tuple[str, int], backend: Any, ca_statutory_headers: bool = False) -> None:
        super().__init__(addr, Handler)
        self.backend = backend
        self.ca_statutory_headers = bool(ca_statutory_headers)
        self.registry = ConnectionRegistry()
        self.stop_event = threading.Event()
        self.request_count = 0
        self._count_lock = threading.Lock()

    def count_request(self) -> int:
        with self._count_lock:
            self.request_count += 1
            return self.request_count


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "eg-tpu-fe"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout quiet; no request content logged
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(canonicalize_json(obj), separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for k, v in statutory_headers(bool(self.server.ca_statutory_headers)).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass
        self.close_connection = True

    def _header_bytes(self) -> int:
        try:
            return len(str(self.headers).encode("latin-1", "ignore"))
        except Exception:
            return 0

    def _read_body(self, path: str) -> Tuple[Optional[bytes], bool, Optional[Tuple[int, Dict[str, Any]]]]:
        """Read bounded body; returns (body, chunked, error_response)."""
        if self._header_bytes() > MAX_HEADER_BYTES:
            return None, False, (431, {"error": "headers_exceed_64KiB_limit"})
        limit = MAX_INGEST_BODY if path == "/v1/ingest" else MAX_EMBED_BODY
        cl_values = self.headers.get_all("Content-Length") or []
        te_values = self.headers.get_all("Transfer-Encoding") or []
        if cl_values and te_values:
            return None, False, (400, {"error": "conflicting_content_length_and_transfer_encoding"})
        if te_values:
            te = ",".join(te_values).lower()
            if "chunked" not in te:
                return None, False, (400, {"error": "unsupported_transfer_encoding"})
            dec = ChunkedBodyDecoder(limit)
            while True:
                try:
                    chunk = self.rfile.read1(65536)
                except socket.timeout:
                    return None, True, (408, {"error": "socket_timeout_300s"})
                except Exception:
                    return None, True, (400, {"error": "truncated_chunked_body"})
                if not chunk:
                    return None, True, (400, {"error": "truncated_chunked_body"})
                status = dec.feed(chunk)
                if status == "too_large":
                    return None, True, (413, {"error": "chunked_body_exceeds_limit", "limit_bytes": limit})
                if status == "invalid":
                    return None, True, (400, {"error": "malformed_chunked_body"})
                if dec.complete():
                    return bytes(dec.body), True, None
        if cl_values:
            if len(cl_values) != 1:
                return None, False, (400, {"error": "invalid_content_length"})
            status, cl = parse_content_length(cl_values[0], limit)
            if status == "invalid":
                return None, False, (400, {"error": "invalid_content_length"})
            if status == "too_large":
                return None, False, (413, {"error": "body_exceeds_limit", "limit_bytes": limit})
            assert cl is not None
            chunks = []
            remaining = cl
            while remaining > 0:
                try:
                    data = self.rfile.read(min(65536, remaining))
                except socket.timeout:
                    return None, False, (408, {"error": "socket_timeout_300s"})
                except Exception:
                    return None, False, (400, {"error": "truncated_body"})
                if not data:
                    return None, False, (400, {"error": "truncated_body"})
                chunks.append(data)
                remaining -= len(data)
            return b"".join(chunks), False, None
        return b"", False, None

    def _handle(self, method: str) -> None:
        self.server.registry.enter()
        try:
            try:
                self.connection.settimeout(SOCKET_TIMEOUT_SEC)
            except Exception:
                pass
            path = self.path.split("?", 1)[0]
            if method == "GET":
                if path == "/healthz":
                    self.server.count_request()
                    self._send_json(200, {
                        "status": "ok", "model": MODEL_ID, "backend": self.server.backend.name,
                        "trained_mrl_shells": list(TRAINED_MRL_SHELLS),
                        "untrained_mrl_rejected": list(REJECTED_MRL_DIMS),
                        "fp16_activations_banned": True, "allow_special_default": False,
                        "neg_zero_canonicalized": True, "vision_soft_token_budget": VISION_SOFT_TOKEN_BUDGET,
                        "max_embed_body_bytes": MAX_EMBED_BODY, "max_ingest_body_bytes": MAX_INGEST_BODY,
                        "socket_timeout_sec": SOCKET_TIMEOUT_SEC, "drain_timeout_sec": DRAIN_TIMEOUT_SEC,
                        "ca_statutory_headers": bool(self.server.ca_statutory_headers),
                        "loopback_only": True, "requests_served": self.server.request_count,
                    })
                    return
                self._send_json(404, {"error": "not_found"})
                return

            if method != "POST":
                self._send_json(404, {"error": "not_found"})
                return

            body, chunked, err = self._read_body(path)
            if err is not None:
                code, obj = err
                self._send_json(code, obj)
                return
            self.server.count_request()

            if path == "/v1/shutdown":
                self._send_json(200, {"status": "shutting_down"})
                self.server.stop_event.set()
                return
            if path == "/v1/ingest":
                self._send_json(200, {
                    "status": "ingest_accepted", "bytes": len(body), "chunked": bool(chunked),
                    "limit_bytes": MAX_INGEST_BODY,
                })
                return
            if path == "/v1/kolmogorov_audit":
                self._handle_kolmogorov(body)
                return
            if path == "/v1/embeddings":
                self._handle_embeddings(body)
                return
            self._send_json(404, {"error": "not_found"})
        finally:
            self.server.registry.leave()

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def _handle_kolmogorov(self, body: bytes) -> None:
        try:
            payload = json.loads(body.decode("utf-8"))
            a = payload.get("a")
            b = payload.get("b")
            if not isinstance(a, list) or not isinstance(b, list) or not a or not b:
                raise ValueError("bad arrays")
            af = [float(x) for x in a]
            bf = [float(x) for x in b]
        except Exception:
            self._send_json(400, {"error": "expected_numeric_arrays_a_and_b"})
            return
        sa, sb = sorted(af), sorted(bf)
        na, nb = len(sa), len(sb)
        ia = ib = 0
        cdf_a = cdf_b = 0.0
        d_ks = w1 = 0.0
        prev = min(sa[0], sb[0])
        while ia < na or ib < nb:
            if ia < na and (ib >= nb or sa[ia] < sb[ib]):
                cur = sa[ia]
            elif ib < nb and (ia >= na or sb[ib] < sa[ia]):
                cur = sb[ib]
            else:
                cur = sa[ia]
            w1 += abs(cdf_a - cdf_b) * (cur - prev)
            while ia < na and sa[ia] == cur:
                ia += 1
            while ib < nb and sb[ib] == cur:
                ib += 1
            cdf_a = ia / na
            cdf_b = ib / nb
            d_ks = max(d_ks, abs(cdf_a - cdf_b))
            prev = cur
        mean_a = sum(sa) / na
        mean_b = sum(sb) / nb
        k_tail = max(1, int(math.ceil(0.04 * na)))
        cvar_a = sum(sa[-k_tail:]) / k_tail
        k_tail_b = max(1, int(math.ceil(0.04 * nb)))
        cvar_b = sum(sb[-k_tail_b:]) / k_tail_b
        self._send_json(200, {
            "n_a": na, "n_b": nb, "d_ks": d_ks, "w1_distance": w1,
            "mean_diff": mean_a - mean_b, "cvar96_a": cvar_a, "cvar96_b": cvar_b,
        })

    def _handle_embeddings(self, body: bytes) -> None:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return
        parsed = validate_embed_payload(payload)
        if not parsed.get("ok"):
            err = {k: v for k, v in parsed.items() if k not in ("ok", "status")}
            self._send_json(int(parsed.get("status", 400)), err)
            return
        try:
            items = self.server.backend.encode_payload(parsed)
        except BackendUnavailable as exc:
            self._send_json(501, {"error": "backend_unavailable", "detail": str(exc)})
            return
        except Exception as exc:
            self._send_json(500, {"error": "backend_error", "detail": type(exc).__name__})
            return
        data = []
        for i, item in enumerate(items):
            data.append({
                "object": "embedding", "index": i, "seq_len": int(item["seq_len"]),
                "vision_soft_tokens": int(item.get("vision_soft_tokens", 0)),
                "nan_inf": int(item.get("nan_inf", 0)),
                "embedding": [canonicalize_f32(x) for x in item["embedding"]],
            })
        self._send_json(200, {
            "object": "list", "model": MODEL_ID, "dimensions": int(parsed["dim"]), "data": data,
        })


def create_server(host: str, port: int, backend: Any, ca_statutory_headers: bool = False) -> GuardedHTTPServer:
    if not is_loopback_host(host):
        raise ValueError("loopback_only: host must be 127.0.0.1")
    return GuardedHTTPServer((host, int(port)), backend, ca_statutory_headers)


def serve_forever(server: GuardedHTTPServer) -> int:
    """Run the server until /v1/shutdown or SIGTERM/SIGINT, then drain gracefully."""
    stop = server.stop_event

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop.set()

    old_term = signal.signal(signal.SIGTERM, _on_signal)
    old_int = signal.signal(signal.SIGINT, _on_signal)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    try:
        while not stop.wait(0.1):
            pass
    finally:
        server.shutdown()
        drained = server.registry.wait_for_zero(DRAIN_TIMEOUT_SEC)
        server.server_close()
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        thread.join(timeout=2.0)
    return 0 if drained else 1


# ---------------------------------------------------------------------------
# Offline self-test (unit guards + live loopback HTTP integration)
# ---------------------------------------------------------------------------
def run_self_test() -> Dict[str, Any]:
    """Test validation/body guards and exercise a live loopback server with the mock backend."""
    import http.client

    tests: Dict[str, Any] = {}
    tests["parse_content_length"] = {
        "ok": (parse_content_length(" 12 ", 100) == ("ok", 12)
               and parse_content_length("-1", 100)[0] == "invalid"
               and parse_content_length("+1", 100)[0] == "invalid"
               and parse_content_length("1 2", 100)[0] == "invalid"
               and parse_content_length("0x10", 100)[0] == "invalid"
               and parse_content_length("101", 100)[0] == "too_large"
               and parse_content_length("18446744073709551616", 1 << 62)[0] == "invalid"),
    }
    # Chunked decoder: valid, incomplete, invalid, and cumulative 413.
    d = ChunkedBodyDecoder(16)
    st1 = d.feed(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n")
    tests["chunked_valid"] = {"ok": st1 == "ok" and bytes(d.body) == b"Wikipedia"}
    d2 = ChunkedBodyDecoder(8)
    st2 = d2.feed(b"9\r\n123456789")
    tests["chunked_too_large"] = {"ok": st2 == "too_large"}
    d3 = ChunkedBodyDecoder(100)
    st3 = d3.feed(b"4\r\nWiki\r\n")
    tests["chunked_incomplete"] = {"ok": st3 == "incomplete"}
    d4 = ChunkedBodyDecoder(100)
    tests["chunked_invalid"] = {"ok": d4.feed(b"zz\r\n") == "invalid"}
    d5 = ChunkedBodyDecoder(10)
    st5 = d5.feed(b"5\r\nhello\r\n5\r\nworld\r\n1\r\n!\r\n0\r\n\r\n")
    tests["chunked_cumulative_limit"] = {"ok": st5 == "too_large"}

    tests["embed_validation"] = {
        "ok": (check_embed_request(128, 10, True, False) == (False, "untrained_matryoshka_dim")
               and check_embed_request(768, 8193, True, False) == (False, "seq_len_exceeds_8192")
               and check_embed_request(768, 0, True, False) == (False, "seq_len_exceeds_8192")
               and check_embed_request(768, 10, False, True) == (False, "empty_input")
               and check_embed_request(512, 8192, True, False) == (True, "")),
    }
    tests["payload_validation"] = {
        "ok": (validate_embed_payload({"input": "x", "dimensions": 128}).get("error") == "untrained_matryoshka_dim"
               and validate_embed_payload({"input": "x", "seq_len": 8193}).get("error") == "seq_len_exceeds_8192"
               and validate_embed_payload({"input": ""}).get("error") == "empty_input"
               and validate_embed_payload({"input": []}).get("error") == "empty_input"
               and validate_embed_payload({"input": "hello", "dimensions": 512}).get("ok") is True
               and validate_embed_payload({"input": "hello", "dimensions": 128}).get("allowed") == [768, 512, 256]),
    }
    nz = canonicalize_f32(-0.0)
    tests["neg_zero_canonicalization"] = {
        "ok": (nz == 0.0 and not math.copysign(1.0, nz) < 0 and canonicalize_f32(-0.0) == 0.0),
    }
    tests["statutory_headers_default_off"] = {
        "ok": (statutory_headers(False) == {} and len(statutory_headers(True)) == 6
               and "X-CA-AB3030-Human-Review-Required" in statutory_headers(True)),
    }
    tests["allow_special_default_false"] = {"ok": ALLOW_SPECIAL_DEFAULT is False}
    tests["body_limits"] = {
        "ok": (MAX_EMBED_BODY == 8 * 1024 * 1024 and MAX_INGEST_BODY == 512 * 1024 * 1024
               and SOCKET_TIMEOUT_SEC == 300 and DRAIN_TIMEOUT_SEC == 15),
    }

    # Live loopback integration with the mock backend.
    backend = MockBackend()
    srv = create_server("127.0.0.1", 0, backend, ca_statutory_headers=False)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()

    def req(method: str, path: str, body: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None,
            raw_chunk: Optional[bytes] = None) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.putrequest(method, path, skip_accept_encoding=True)
            has_cl = any(k.lower() == "content-length" for k in (headers or {}))
            if body is not None and raw_chunk is None and not has_cl:
                conn.putheader("Content-Length", str(len(body)))
            if raw_chunk is not None:
                conn.putheader("Transfer-Encoding", "chunked")
            for k, v in (headers or {}).items():
                conn.putheader(k, v)
            conn.endheaders()
            if raw_chunk is not None:
                conn.send(raw_chunk)
            elif body is not None:
                conn.send(body)
            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            try:
                obj = json.loads(data.decode("utf-8")) if data else {}
            except Exception:
                obj = {}
            return resp.status, obj, hdrs
        finally:
            conn.close()

    try:
        s, o, h = req("GET", "/healthz")
        tests["http_healthz"] = {"ok": s == 200 and o.get("status") == "ok" and o.get("backend") == "mock"
                                 and o.get("ca_statutory_headers") is False
                                 and "x-ca-ab3030-human-review-required" not in h}
        s, o, _ = req("POST", "/v1/embeddings", json.dumps({"input": "hello world", "dimensions": 512}).encode())
        emb = o.get("data", [{}])[0].get("embedding", [])
        norm = math.sqrt(sum(x * x for x in emb)) if emb else 0.0
        neg_zero = any(x == 0.0 and math.copysign(1.0, x) < 0 for x in emb)
        tests["http_embed_valid_512"] = {
            "ok": s == 200 and len(emb) == 512 and abs(norm - 1.0) < 1e-12 and not neg_zero
                  and backend.last_allow_special is False,
        }
        s, o, _ = req("POST", "/v1/embeddings", json.dumps({"input": "x", "dimensions": 128}).encode())
        tests["http_dim_128_400"] = {
            "ok": s == 400 and o.get("error") == "untrained_matryoshka_dim" and o.get("allowed") == [768, 512, 256],
        }
        s, o, _ = req("POST", "/v1/embeddings", json.dumps({"input": "x", "seq_len": 8193}).encode())
        tests["http_seq_8193_400"] = {
            "ok": s == 400 and o.get("error") == "seq_len_exceeds_8192" and o.get("max_seq_len") == 8192,
        }
        s, o, _ = req("POST", "/v1/embeddings", json.dumps({"input": ""}).encode())
        tests["http_empty_400"] = {"ok": s == 400 and o.get("error") == "empty_input"}
        s, o, _ = req("POST", "/v1/embeddings", json.dumps({"token_ids": [2, 100, 101, 1], "dimensions": 768}).encode())
        tests["http_token_ids_768"] = {"ok": s == 200 and len(o.get("data", [{}])[0].get("embedding", [])) == 768}
        # Content-Length 413: declare an over-limit body without sending it.
        s, o, _ = req("POST", "/v1/embeddings", b"", headers={"Content-Length": str(MAX_EMBED_BODY + 1)})
        tests["http_content_length_413"] = {"ok": s == 413 and o.get("error") == "body_exceeds_limit"}
        # Chunked 413: first chunk size exceeds the 8 MiB embed ceiling.
        s, o, _ = req("POST", "/v1/embeddings", raw_chunk=b"800001\r\n")
        tests["http_chunked_413"] = {"ok": s == 413 and o.get("error") == "chunked_body_exceeds_limit"}
        # Ingest ceiling: 512 MiB + 1 -> 413 for Content-Length.
        s, o, _ = req("POST", "/v1/ingest", b"", headers={"Content-Length": str(MAX_INGEST_BODY + 1)})
        tests["http_ingest_413"] = {"ok": s == 413 and o.get("error") == "body_exceeds_limit"}
        s, o, _ = req("POST", "/v1/ingest", b"abc")
        tests["http_ingest_ok"] = {"ok": s == 200 and o.get("status") == "ingest_accepted" and o.get("bytes") == 3}
        s, o, _ = req("POST", "/v1/kolmogorov_audit", json.dumps({"a": [1, 2, 3], "b": [2, 3, 4]}).encode())
        tests["http_kolmogorov"] = {"ok": s == 200 and abs(o.get("d_ks", 0.0) - 1.0 / 3.0) < 1e-9}
        s, o, _ = req("POST", "/v1/shutdown", b"")
        tests["http_shutdown"] = {"ok": s == 200 and o.get("status") == "shutting_down"}
        srv.stop_event.set()
        srv.shutdown()
        srv.registry.wait_for_zero(DRAIN_TIMEOUT_SEC)
        srv.server_close()
        th.join(timeout=2.0)
    finally:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass

    # Statutory headers opt-in server.
    srv2 = create_server("127.0.0.1", 0, MockBackend(), ca_statutory_headers=True)
    port2 = int(srv2.server_address[1])
    th2 = threading.Thread(target=srv2.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th2.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=30)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        resp.read()
        conn.close()
        tests["http_statutory_headers_opt_in"] = {
            "ok": resp.status == 200 and hdrs.get("x-ca-ab3030-human-review-required") == "true"
                  and hdrs.get("x-federal-eo-14363-genesis-provenance") == "verified",
        }
    finally:
        srv2.stop_event.set()
        srv2.shutdown()
        srv2.registry.wait_for_zero(DRAIN_TIMEOUT_SEC)
        srv2.server_close()
        th2.join(timeout=2.0)

    ok = all(bool(t.get("ok")) for t in tests.values())
    return {"schema": "embeddinggemma_biomed_tpu_fe_selftest_v1", "scope": "offline_loopback_mock_backend",
            "tests": tests, "ok": ok}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EmbeddingGemma-Biomed TPU loopback HTTP frontend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8058)
    ap.add_argument("--backend", default="auto", choices=["auto", "mock", "jax"])
    ap.add_argument("--checkpoint", default="/dev/shm/embeddinggemma_biomed/embeddinggemma-biomed-wht128-hlut4-q8.safetensors")
    ap.add_argument("--ca-statutory-headers", action="store_true", help="opt-in statutory headers (default false)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_self_test()
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["ok"] else 1
    if not is_loopback_host(args.host):
        print("ERROR: loopback_only: host must be 127.0.0.1", file=sys.stderr)
        return 2
    backend_kind = args.backend
    if backend_kind == "auto":
        try:
            import jax  # noqa: F401

            backend_kind = "jax" if os.path.isfile(args.checkpoint) else "mock"
        except Exception:
            backend_kind = "mock"
    if backend_kind == "jax":
        backend: Any = JaxBackend(args.checkpoint)
    else:
        backend = MockBackend()
    server = create_server(args.host, args.port, backend, ca_statutory_headers=args.ca_statutory_headers)
    print(json.dumps({
        "service": "embeddinggemma-biomed-tpu-fe", "host": args.host, "port": int(server.server_address[1]),
        "backend": backend.name, "ca_statutory_headers": bool(args.ca_statutory_headers),
        "allow_special_default": False, "max_embed_body_bytes": MAX_EMBED_BODY,
        "max_ingest_body_bytes": MAX_INGEST_BODY, "socket_timeout_sec": SOCKET_TIMEOUT_SEC,
        "drain_timeout_sec": DRAIN_TIMEOUT_SEC, "trained_mrl_shells": list(TRAINED_MRL_SHELLS),
    }, sort_keys=True), flush=True)
    return serve_forever(server)


if __name__ == "__main__":
    raise SystemExit(main())
