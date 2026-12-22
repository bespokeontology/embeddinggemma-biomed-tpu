#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained JAX + jax.experimental.pallas engine for google/embeddinggemma-biomed
WHT128-HLUT4 on Google Cloud TPU Trillium (v6e) and Free Google Colab TPU (v5e).

Hardware contracts
------------------
* v6e (Trillium): ``128 MiB`` VMEM budget, ``256x256`` MXU tile.
* v5e (Colab):    ``16 MiB`` VMEM budget, ``128x128`` MXU tile.
* Weights and activations are ``BF16`` in HBM (FP32 accumulation, FP32 softmax/RMSNorm);
  ``FP16`` activations are never used.
* The packed checkpoint stores orthonormal Rademacher-signed WHT128 rotations of the
  weights (``Q8`` / ``HLUT6`` / ``HLUT4``). A matmul is evaluated in the rotated domain:
  ``y = wht128(x) @ dequant_rotated(W)^T`` because ``W = iwht128(W_rot)`` and ``iwht128``
  is the transpose of ``wht128`` for an orthonormal signed Walsh-Hadamard transform.
  The activation transform is fused into the Pallas kernel and also available as a JAX/XLA
  fallback.
* Text/single-cell backbone: ``24`` layers, hidden ``512``, FFN ``2048``, ``4`` query heads,
  symmetric sliding-window ``1024`` (half-window ``512``) on layers ``l % 6 != 5`` with
  ``head_dim = 256`` and ``n_kv_heads = 2``; global layers ``5, 11, 17, 23`` use
  ``head_dim = 512`` and ``n_kv_heads = 1``. Per-Layer Embedding (PLE) dimension ``512``.
* Vision encoder: ``16`` layers, width ``768``, FFN ``3072``, ``12`` heads of ``64`` dims,
  2D RoPE ``theta = 100``, ``16x16`` patches, ``3x3`` spatial merge. Aspect-preserving grid
  selection defaults to a ``560`` soft-token budget (clamped to ``[70, 1120]``).
* Output: ``768d`` raw embedding -> trained Matryoshka shells ``{768, 512, 256}`` with
  post-slice ``FP64`` L2 normalization. ``128d`` is rejected fail-closed.

The module never requires JAX at import time. All JAX imports are guarded and performed
inside functions so that offline AST/CPU verification works on machines without JAX.
``numpy`` is optional at import time as well; functions that need it check at call time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

try:  # Optional at import time: offline AST checks and CPU metrology do not need JAX.
    import numpy as _np
except Exception:  # pragma: no cover - exercised only on minimal environments
    _np = None

try:  # Optional at import time.
    import jax as _jax
    import jax.numpy as _jnp
    from jax.experimental import pallas as _pl
    from jax.experimental.pallas import tpu as _pltpu

    HAVE_JAX = True
except Exception:  # pragma: no cover
    _jax = None
    _jnp = None
    _pl = None
    _pltpu = None
    HAVE_JAX = False

HAVE_NUMPY = _np is not None

# ---------------------------------------------------------------------------
# Model and hardware constants
# ---------------------------------------------------------------------------
TEXT_LAYERS = 24
TEXT_HIDDEN = 512
TEXT_FFN = 2048
TEXT_PLE_DIM = 512
TEXT_OUT_DIM = 768
TEXT_Q_HEADS = 4
SWA_WINDOW = 1024
SWA_HALF_WINDOW = 512
HEAD_DIM_SWA = 256
HEAD_DIM_FULL = 512
ROPE_BASE_SWA = 10000.0
ROPE_BASE_FULL = 1000000.0
RMS_EPS = 1e-6
VOCAB_SIZE = 262144
SWA_PATTERN = tuple((i % 6) != 5 for i in range(TEXT_LAYERS))
N_KV_HEADS = tuple(2 if SWA_PATTERN[i] else 1 for i in range(TEXT_LAYERS))

VISION_LAYERS = 16
VISION_DIM = 768
VISION_FFN = 3072
VISION_HEADS = 12
VISION_HEAD_DIM = 64
VISION_PATCH = 16
VISION_MERGE = 3
VISION_POS_SIZE = 10240
VISION_ROPE_THETA = 100.0
VISION_MAX_SOFT_TOKENS = 560
VISION_MIN_SOFT_TOKENS = 70
VISION_MAX_SOFT_TOKENS_CLAMP = 1120
VISION_OUT_DIM = 512

IMAGE_BEG_ID = 255999
IMAGE_TOK_ID = 258880
IMAGE_END_ID = 258882
BOS_ID = 2
EOS_ID = 1

MRL_SHELLS = (768, 512, 256)
REJECTED_MRL_DIMS = (128,)
MAX_SEQ_LEN = 8192

# Hardware VMEM / MXU contracts.
VMEM_BUDGET_BYTES = 128 * 1024 * 1024  # v6e Trillium: 128 MiB VMEM
V5E_VMEM_BUDGET_BYTES = 16 * 1024 * 1024  # v5e: 16 MiB VMEM
TILE_V6E = (256, 256)
TILE_V5E = (128, 128)
VMEM_BUDGET_MIB = 128

# Checkpoint accounting constants (kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4 v1.0.1 Q8-FFN promoted).
CHECKPOINT_BYTES = 565121600
CHECKPOINT_MIB = 538.94
CHECKPOINT_TENSORS = 1067
PACKED_COMPUTE_BYTES = 230784064
PACKED_COMPUTE_MIB = 220.09
PACKED_TEXT_BYTES = 145620992
PACKED_VISION_BYTES = 85163072
TOKEN_EMBD_BYTES = 268435456  # 262144 x 512 x 2 B BF16
CANONICAL_GENES = 18080

# Group sizes for the three packed formats.
Q8_GROUP = 32
HLUT6_GROUP = 64
HLUT4_GROUP = 32
WHT_BLOCK = 128


class UntrainedMatryoshkaDimError(ValueError):
    """Raised when an untrained Matryoshka shell (e.g. 128d) is requested."""


class PackedWeight(NamedTuple):
    """A packed WHT128-rotated weight matrix in its stored (rotated) domain.

    ``kind`` is one of ``"q8"``, ``"hlut6"``, ``"hlut4"``. ``q`` has the checkpoint layout:
    ``q8``: int8 [N, K]; ``hlut6``: uint8 [N, K*3/4] (4x6-bit little-endian packing);
    ``hlut4``: uint8 [N, K/2] (low nibble = even k, high nibble = odd k).
    ``scales`` is BF16 [N, K//group]; ``codebook`` is F32 [16] for HLUT4 only.
    """

    kind: str
    q: Any
    scales: Any
    codebook: Any = None


def _packed_flatten(pw: "PackedWeight"):
    return (pw.q, pw.scales, pw.codebook), pw.kind


def _packed_unflatten(kind: str, children):
    return PackedWeight(kind, children[0], children[1], children[2])


if HAVE_JAX:  # Register PackedWeight as a JAX pytree with a static kind field.
    _jax.tree_util.register_pytree_node(PackedWeight, _packed_flatten, _packed_unflatten)


# ---------------------------------------------------------------------------
# Optional dependency guards
# ---------------------------------------------------------------------------
def _require_numpy():
    if _np is None:
        raise RuntimeError("numpy is required for this operation")
    return _np


def _require_jax():
    if not HAVE_JAX:
        raise RuntimeError("jax is not installed; install jax[tpu] on a TPU VM or jax on CPU")
    return _jax, _jnp, _pl, _pltpu


# ---------------------------------------------------------------------------
# WHT128 signed Walsh-Hadamard isometry (exact match to src/eg_hlut4.hpp)
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1


def eg_wht_sign_word(cb: int, hi: int) -> int:
    """SplitMix64-derived Rademacher sign word for WHT128 block ``cb`` (hi = 0 or 1)."""
    z = (0xC3116E44A0000001 + (int(cb) * 2 + int(hi)) * 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def wht128_sign_vector(cb: int) -> Any:
    """Return the 128-element +/-1 Rademacher sign vector for block ``cb`` as float32."""
    np = _require_numpy()
    s0 = eg_wht_sign_word(cb, 0)
    s1 = eg_wht_sign_word(cb, 1)
    signs = np.empty(128, dtype=np.float32)
    for i in range(64):
        signs[i] = -1.0 if ((s0 >> i) & 1) else 1.0
        signs[64 + i] = -1.0 if ((s1 >> i) & 1) else 1.0
    return signs


def make_sign_table(n_blocks: int) -> Any:
    """Return [n_blocks, 128] float32 sign table for block indices 0..n_blocks-1."""
    np = _require_numpy()
    return np.stack([wht128_sign_vector(b) for b in range(int(n_blocks))], axis=0)


def make_wht128_matrix() -> Any:
    """Unnormalized Walsh-Hadamard matrix H_128 (entries +/-1), float64 for exact checks."""
    np = _require_numpy()
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h


def _fwht128_last_np(x: Any) -> Any:
    """Unnormalized in-place-style FWHT along the last axis (length 128)."""
    np = _require_numpy()
    orig = x.shape
    y = np.asarray(x, dtype=np.float64).reshape(-1, 128)
    for s in range(7):
        stride = 1 << s
        z = y.reshape(y.shape[0], 128 // (2 * stride), 2, stride)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        y = np.concatenate([a + b, a - b], axis=-1).reshape(y.shape[0], 128)
    return y.reshape(orig)


def wht128_signed_np(x: Any) -> Any:
    """Forward signed WHT128: (1/sqrt(128)) * H_128 * D_s * x over each 128-block.

    Matches ``eg::wht128_signed_inplace`` block-for-block (block index = position of the
    128-block inside the row). Accepts [..., K] with K a multiple of 128.
    """
    np = _require_numpy()
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] % 128 != 0:
        raise ValueError("last dimension must be a multiple of 128")
    orig = x.shape
    nblk = orig[-1] // 128
    y = x.reshape(-1, nblk, 128)
    signs = make_sign_table(nblk).astype(np.float64)
    y = y * signs[None, :, :]
    y = _fwht128_last_np(y)
    y = y * (1.0 / math.sqrt(128.0))
    return y.reshape(orig)


def iwht128_signed_np(y: Any) -> Any:
    """Inverse signed WHT128: D_s * (1/sqrt(128)) * H_128 * y over each 128-block."""
    np = _require_numpy()
    y = np.asarray(y, dtype=np.float64)
    if y.shape[-1] % 128 != 0:
        raise ValueError("last dimension must be a multiple of 128")
    orig = y.shape
    nblk = orig[-1] // 128
    z = y.reshape(-1, nblk, 128)
    z = _fwht128_last_np(z) * (1.0 / math.sqrt(128.0))
    signs = make_sign_table(nblk).astype(np.float64)
    z = z * signs[None, :, :]
    return z.reshape(orig)


# ---------------------------------------------------------------------------
# Packed-weight dequantization (rotated domain) in NumPy
# ---------------------------------------------------------------------------
def bf16_to_f32_np(u16: Any) -> Any:
    """Convert BF16 bit patterns (uint16) to float32."""
    np = _require_numpy()
    u = np.asarray(u16, dtype=np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


def dequant_rotated_np(kind: str, q: Any, scales_bf16: Any, codebook: Any = None) -> Any:
    """Dequantize a packed weight to the WHT128-rotated domain (no inverse transform).

    Returns float32 [N, K]. The result is the rotated-domain matrix that multiplies a
    forward-WHT-transformed activation.
    """
    np = _require_numpy()
    q = np.asarray(q)
    sc = bf16_to_f32_np(scales_bf16).astype(np.float32)
    if kind == "q8":
        n, k = q.shape
        if k % Q8_GROUP != 0 or sc.shape != (n, k // Q8_GROUP):
            raise ValueError("q8 layout mismatch")
        w = q.astype(np.float32).reshape(n, k // Q8_GROUP, Q8_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(np.float32)
    if kind == "hlut6":
        n, packed_cols = q.shape
        if packed_cols % 3 != 0:
            raise ValueError("hlut6 packed width must be divisible by 3")
        k = packed_cols * 4 // 3
        if k % HLUT6_GROUP != 0 or sc.shape != (n, k // HLUT6_GROUP):
            raise ValueError("hlut6 layout mismatch")
        b = q.reshape(n, k // 4, 3).astype(np.uint32)
        w32 = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        v0 = (w32 & 0x3F).astype(np.float32) - 32.0
        v1 = ((w32 >> 6) & 0x3F).astype(np.float32) - 32.0
        v2 = ((w32 >> 12) & 0x3F).astype(np.float32) - 32.0
        v3 = ((w32 >> 18) & 0x3F).astype(np.float32) - 32.0
        w = np.stack([v0, v1, v2, v3], axis=-1).reshape(n, k)
        w = w.reshape(n, k // HLUT6_GROUP, HLUT6_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(np.float32)
    if kind == "hlut4":
        n, half_cols = q.shape
        k = half_cols * 2
        if k % HLUT4_GROUP != 0 or sc.shape != (n, k // HLUT4_GROUP):
            raise ValueError("hlut4 layout mismatch")
        if codebook is None:
            raise ValueError("hlut4 requires a 16-entry codebook")
        cb = np.asarray(codebook, dtype=np.float32)
        if cb.shape != (16,):
            raise ValueError("hlut4 codebook must have 16 entries")
        qi = q.astype(np.int32)
        lo = cb[qi & 0x0F]
        hi = cb[(qi >> 4) & 0x0F]
        w = np.stack([lo, hi], axis=-1).reshape(n, k)
        w = w.reshape(n, k // HLUT4_GROUP, HLUT4_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(np.float32)
    raise ValueError("unknown packed kind: %s" % kind)


def dequant_dense_np(kind: str, q: Any, scales_bf16: Any, codebook: Any = None) -> Any:
    """Reconstruct the dense [N, K] weight matrix via inverse signed WHT128."""
    np = _require_numpy()
    w_rot = dequant_rotated_np(kind, q, scales_bf16, codebook)
    return iwht128_signed_np(w_rot).astype(np.float32)


def packed_dims(pw: PackedWeight) -> Tuple[int, int]:
    """Return (N, K) for a PackedWeight."""
    n = int(pw.q.shape[0])
    if pw.kind == "q8":
        k = int(pw.q.shape[1])
    elif pw.kind == "hlut4":
        k = int(pw.q.shape[1]) * 2
    elif pw.kind == "hlut6":
        k = int(pw.q.shape[1]) * 4 // 3
    else:
        raise ValueError("unknown packed kind: %s" % pw.kind)
    return n, k


# ---------------------------------------------------------------------------
# VMEM / MXU tile budgeting
# ---------------------------------------------------------------------------
def vmem_usage_bytes(m_blk: int, n_blk: int, k_blk: int) -> int:
    """Conservative resident VMEM accounting for one packed matmul tile.

    Counts the FP32 accumulator, BF16 activation block and rotated copy, BF16 weight
    block and unpacked copy, packed weight block, scales, and sign table. Actual Pallas
    scratch is smaller because some buffers are aliased, so this is an upper bound.
    """
    acc = m_blk * n_blk * 4
    x_in = m_blk * k_blk * 2
    x_rot = m_blk * k_blk * 2
    w_raw = n_blk * k_blk * 2
    w_bf = n_blk * k_blk * 2
    q_bytes = n_blk * k_blk  # worst case 1 byte per weight (q8); hlut4/6 are smaller
    scales = n_blk * (k_blk // 32) * 2
    signs = (k_blk // 128) * 128 * 2
    return int(acc + x_in + x_rot + w_raw + w_bf + q_bytes + scales + signs)


def assert_vmem_budget(m_blk: int, n_blk: int, k_blk: int, budget_bytes: int) -> int:
    """Raise if the tile accounting exceeds the hardware VMEM budget; return bytes used."""
    used = vmem_usage_bytes(m_blk, n_blk, k_blk)
    if used > int(budget_bytes):
        raise MemoryError("VMEM tile accounting %d B exceeds budget %d B" % (used, int(budget_bytes)))
    return used


def detect_tpu_profile() -> Dict[str, Any]:
    """Detect TPU generation, HBM limit, VMEM budget and MXU tile without failing on CPU."""
    prof: Dict[str, Any] = {
        "jax_available": HAVE_JAX,
        "numpy_available": HAVE_NUMPY,
        "platform": "cpu",
        "device_kind": "cpu",
        "device_count": 1,
        "is_v6e": False,
        "is_v5e": False,
        "tile_n": TILE_V5E[0],
        "tile_k": TILE_V5E[1],
        "mxu_tile": list(TILE_V5E),
        "vmem_budget_bytes": V5E_VMEM_BUDGET_BYTES,
        "vmem_budget_mib": 16,
        "hbm_limit_bytes": 0,
        "hbm_limit_gib": 0.0,
        "jax_version": "",
        "libtpu_version": "",
    }
    if HAVE_JAX:
        try:
            import jax

            prof["jax_version"] = str(getattr(jax, "__version__", ""))
            devs = jax.devices()
            prof["device_count"] = len(devs)
            dev = devs[0]
            prof["platform"] = str(getattr(dev, "platform", "cpu"))
            kind = str(getattr(dev, "device_kind", "cpu"))
            prof["device_kind"] = kind
            low = kind.lower()
            if prof["platform"] == "tpu":
                if "v6e" in low or "trillium" in low:
                    prof["is_v6e"] = True
                    prof["tile_n"], prof["tile_k"] = TILE_V6E
                    prof["mxu_tile"] = list(TILE_V6E)
                    prof["vmem_budget_bytes"] = VMEM_BUDGET_BYTES
                    prof["vmem_budget_mib"] = VMEM_BUDGET_MIB
                elif "v5e" in low or "v5 lite" in low or "v5lite" in low:
                    prof["is_v5e"] = True
                    prof["tile_n"], prof["tile_k"] = TILE_V5E
                    prof["mxu_tile"] = list(TILE_V5E)
                    prof["vmem_budget_bytes"] = V5E_VMEM_BUDGET_BYTES
                    prof["vmem_budget_mib"] = 16
                else:
                    # Unknown TPU generation: use the conservative v5e tile.
                    prof["tile_n"], prof["tile_k"] = TILE_V5E
                    prof["mxu_tile"] = list(TILE_V5E)
                    prof["vmem_budget_bytes"] = V5E_VMEM_BUDGET_BYTES
                    prof["vmem_budget_mib"] = 16
            try:
                mem = dev.memory_stats() or {}
                limit = int(mem.get("bytes_limit", 0))
                prof["hbm_limit_bytes"] = limit
                prof["hbm_limit_gib"] = limit / float(1 << 30)
            except Exception:
                pass
        except Exception:
            pass
    return prof


# ---------------------------------------------------------------------------
# JAX helpers (imports guarded; these functions raise if JAX is absent)
# ---------------------------------------------------------------------------
def _fwht128_last_jnp(x: Any) -> Any:
    """Unnormalized FWHT along the last axis (length 128) for a JAX array."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    orig = x.shape
    y = x.reshape(-1, 128)
    for s in range(7):
        stride = 1 << s
        z = y.reshape(y.shape[0], 128 // (2 * stride), 2, stride)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        y = jnp.concatenate([a + b, a - b], axis=-1).reshape(y.shape[0], 128)
    y = y * jnp.float32(1.0 / math.sqrt(128.0))
    return y.reshape(orig)


def _rotate_activation_jax(x: Any, signs: Any) -> Any:
    """Apply the signed WHT128 to each 128-block of the last axis of x [M, K]."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    m, k = x.shape
    xr = x.astype(jnp.float32).reshape(m, k // 128, 128) * signs[None, :, :].astype(jnp.float32)
    xr = xr.reshape(m * (k // 128), 128)
    xr = _fwht128_last_jnp(xr)
    return xr.reshape(m, k).astype(jnp.bfloat16)


def _dequant_rotated_jax(kind: str, q: Any, scales: Any, codebook: Any) -> Any:
    """JAX/XLA version of dequant_rotated_np (returns BF16 [N, K])."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    if kind == "q8":
        n, k = q.shape
        sc = scales.astype(jnp.float32)
        w = q.astype(jnp.float32).reshape(n, k // Q8_GROUP, Q8_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(jnp.bfloat16)
    if kind == "hlut6":
        n, packed_cols = q.shape
        k = packed_cols * 4 // 3
        b = q.reshape(n, k // 4, 3).astype(jnp.uint32)
        w32 = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        v0 = (w32 & 0x3F).astype(jnp.float32) - 32.0
        v1 = ((w32 >> 6) & 0x3F).astype(jnp.float32) - 32.0
        v2 = ((w32 >> 12) & 0x3F).astype(jnp.float32) - 32.0
        v3 = ((w32 >> 18) & 0x3F).astype(jnp.float32) - 32.0
        w = jnp.stack([v0, v1, v2, v3], axis=-1).reshape(n, k)
        sc = scales.astype(jnp.float32)
        w = w.reshape(n, k // HLUT6_GROUP, HLUT6_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(jnp.bfloat16)
    if kind == "hlut4":
        n, half_cols = q.shape
        k = half_cols * 2
        qi = q.astype(jnp.int32)
        cb = codebook.astype(jnp.float32)
        lo = cb[qi & 0x0F]
        hi = cb[(qi >> 4) & 0x0F]
        w = jnp.stack([lo, hi], axis=-1).reshape(n, k)
        sc = scales.astype(jnp.float32)
        w = w.reshape(n, k // HLUT4_GROUP, HLUT4_GROUP) * sc[:, :, None]
        return w.reshape(n, k).astype(jnp.bfloat16)
    raise ValueError("unknown packed kind: %s" % kind)


def _packed_matmul_xla(x: Any, q: Any, scales: Any, codebook: Any, kind: str, signs: Any) -> Any:
    """JAX/XLA fallback packed matmul: rotate activations, dequantize, FP32-accumulate."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    x_rot = _rotate_activation_jax(x, signs)
    w_rot = _dequant_rotated_jax(kind, q, scales, codebook)
    return _jax.lax.dot_general(
        x_rot, w_rot, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)


_SIGN_TABLE_CACHE: Dict[int, Any] = {}
_MATMUL_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _get_sign_table_jax(k_dim: int) -> Any:
    _jax, jnp, _pl, _pltpu = _require_jax()
    if k_dim not in _SIGN_TABLE_CACHE:
        _SIGN_TABLE_CACHE[k_dim] = jnp.asarray(make_sign_table(k_dim // 128), dtype=jnp.bfloat16)
    return _SIGN_TABLE_CACHE[k_dim]


def build_pallas_packed_matmul(
    kind: str,
    n_dim: int,
    k_dim: int,
    tile_n: int = 256,
    tile_k: int = 256,
    vmem_budget_bytes: int = VMEM_BUDGET_BYTES,
) -> Any:
    """Build a Pallas Mosaic packed matmul for ``WHT128`` Q8 / HLUT6 / HLUT4 weights.

    The kernel fuses the activation WHT128 transform, weight unpacking/dequantization in
    the rotated domain, and a BF16 MXU dot with FP32 accumulation over the K grid. Tiles
    are ``256x256`` on v6e and ``128x128`` on v5e; the K block is a multiple of 128 so
    every WHT block and every scale group boundary is aligned. Returns a callable
    ``fn(x, q, scales, codebook)`` with ``x`` [M, K] BF16 and the checkpoint layouts for
    ``q`` / ``scales`` / ``codebook``.
    """
    _jax, jnp, pl, pltpu = _require_jax()
    kind = str(kind)
    if kind not in ("q8", "hlut6", "hlut4"):
        raise ValueError("unknown packed kind: %s" % kind)
    if k_dim % WHT_BLOCK != 0:
        raise ValueError("K must be a multiple of 128 for WHT128 tiles")
    if n_dim % 8 != 0:
        raise ValueError("N must be a multiple of 8")

    n_blk = min(int(n_dim), int(tile_n))
    while n_dim % n_blk != 0:
        n_blk //= 2
    if n_blk < 8:
        raise ValueError("cannot tile N=%d with tile_n=%d" % (n_dim, tile_n))
    k_blk = min(int(k_dim), int(tile_k))
    while k_dim % k_blk != 0 or k_blk % WHT_BLOCK != 0:
        k_blk //= 2
    if k_blk < WHT_BLOCK:
        raise ValueError("cannot tile K=%d with tile_k=%d" % (k_dim, tile_k))
    k_steps = k_dim // k_blk
    group = Q8_GROUP if kind == "q8" else (HLUT6_GROUP if kind == "hlut6" else HLUT4_GROUP)
    q_block_w = k_blk if kind == "q8" else (k_blk * 3 // 4 if kind == "hlut6" else k_blk // 2)
    sc_block_w = k_blk // group
    sign_rows = k_blk // WHT_BLOCK
    signs_full = _get_sign_table_jax(k_dim)

    def call_fn(x: Any, q: Any, scales: Any, codebook: Any = None) -> Any:
        m_dim = int(x.shape[0])
        m_blk = min(int(tile_n), ((m_dim + 7) // 8) * 8) if m_dim < int(tile_n) else int(tile_n)
        if m_blk < 8:
            m_blk = 8
        m_pad = ((m_dim + m_blk - 1) // m_blk) * m_blk
        # Conservative VMEM budget check for the largest tile actually scheduled.
        assert_vmem_budget(m_blk, n_blk, k_blk, vmem_budget_bytes)
        x_in = jnp.pad(x, ((0, m_pad - m_dim), (0, 0))) if m_pad != m_dim else x
        if codebook is None:
            cb = jnp.zeros((16,), dtype=jnp.float32)
        else:
            cb = codebook.astype(jnp.float32)

        def kernel(lut_ref: Any, x_ref: Any, q_ref: Any, sc_ref: Any, sign_ref: Any,
                   o_ref: Any, acc_ref: Any) -> None:
            k_idx = pl.program_id(2)

            @pl.when(k_idx == 0)
            def _zero() -> None:
                acc_ref[...] = jnp.zeros_like(acc_ref)

            # Fused forward signed WHT128 on the activation tile.
            xb = x_ref[...]
            xr = (xb.astype(jnp.float32).reshape(m_blk, k_blk // WHT_BLOCK, WHT_BLOCK)
                  * sign_ref[...].astype(jnp.float32)[None, :, :])
            xr = xr.reshape(m_blk * (k_blk // WHT_BLOCK), WHT_BLOCK)
            xr = _fwht128_last_jnp(xr).reshape(m_blk, k_blk).astype(jnp.bfloat16)

            if kind == "q8":
                w = q_ref[...].astype(jnp.float32)
                sc = sc_ref[...].astype(jnp.float32)
                w = (w.reshape(n_blk, k_blk // Q8_GROUP, Q8_GROUP) * sc[:, :, None]).reshape(n_blk, k_blk)
            elif kind == "hlut6":
                qb = q_ref[...].reshape(n_blk, k_blk // 4, 3).astype(jnp.uint32)
                w32 = qb[:, :, 0] | (qb[:, :, 1] << 8) | (qb[:, :, 2] << 16)
                v0 = (w32 & 0x3F).astype(jnp.float32) - 32.0
                v1 = ((w32 >> 6) & 0x3F).astype(jnp.float32) - 32.0
                v2 = ((w32 >> 12) & 0x3F).astype(jnp.float32) - 32.0
                v3 = ((w32 >> 18) & 0x3F).astype(jnp.float32) - 32.0
                w = jnp.stack([v0, v1, v2, v3], axis=-1).reshape(n_blk, k_blk)
                sc = sc_ref[...].astype(jnp.float32)
                w = (w.reshape(n_blk, k_blk // HLUT6_GROUP, HLUT6_GROUP) * sc[:, :, None]).reshape(n_blk, k_blk)
            else:
                qb = q_ref[...].astype(jnp.int32)
                lo = lut_ref[qb & 0x0F]
                hi = lut_ref[(qb >> 4) & 0x0F]
                w = jnp.stack([lo, hi], axis=-1).reshape(n_blk, k_blk)
                sc = sc_ref[...].astype(jnp.float32)
                w = (w.reshape(n_blk, k_blk // HLUT4_GROUP, HLUT4_GROUP) * sc[:, :, None]).reshape(n_blk, k_blk)

            w_bf = jnp.transpose(w, (1, 0)).astype(jnp.bfloat16)
            acc_ref[...] = acc_ref[...] + _jax.lax.dot_general(
                xr, w_bf, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )

            @pl.when(k_idx == k_steps - 1)
            def _store() -> None:
                o_ref[...] = acc_ref[...].astype(jnp.bfloat16)

        out = pl.pallas_call(
            kernel,
            out_shape=_jax.ShapeDtypeStruct((m_pad, int(n_dim)), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(m_pad // m_blk, int(n_dim) // n_blk, k_steps),
                in_specs=[
                    pl.BlockSpec((m_blk, k_blk), lambda i, j, l, _: (i, l)),
                    pl.BlockSpec((n_blk, q_block_w), lambda i, j, l, _: (j, l)),
                    pl.BlockSpec((n_blk, sc_block_w), lambda i, j, l, _: (j, l)),
                    pl.BlockSpec((sign_rows, WHT_BLOCK), lambda i, j, l, _: (l, 0)),
                ],
                out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, l, _: (i, j)),
                scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary")
            ),
        )(cb, x_in, q, scales, signs_full)
        return out[:m_dim]

    return call_fn


def get_packed_matmul(
    kind: str,
    n_dim: int,
    k_dim: int,
    tile_n: int,
    tile_k: int,
    vmem_budget_bytes: int,
    use_pallas: bool = True,
) -> Any:
    """Return a cached packed matmul callable (Pallas on TPU, XLA fallback otherwise)."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    on_tpu = False
    try:
        on_tpu = str(_jax.devices()[0].platform) == "tpu"
    except Exception:
        on_tpu = False
    use_pallas = bool(use_pallas and on_tpu)
    key = (kind, int(n_dim), int(k_dim), int(tile_n), int(tile_k), int(vmem_budget_bytes), use_pallas)
    if key in _MATMUL_CACHE:
        return _MATMUL_CACHE[key]
    if use_pallas:
        fn = build_pallas_packed_matmul(kind, int(n_dim), int(k_dim), int(tile_n), int(tile_k),
                                        int(vmem_budget_bytes))
    else:
        signs = _get_sign_table_jax(int(k_dim))

        def fn(x: Any, q: Any, scales: Any, codebook: Any = None) -> Any:
            return _packed_matmul_xla(x, q, scales, codebook, kind, signs)

    _MATMUL_CACHE[key] = fn
    return fn


def _linear_packed(x: Any, pw: PackedWeight, cfg: Dict[str, Any]) -> Any:
    """Apply a packed weight [N, K] to x [..., K] with the configured tile policy."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    n_dim, k_dim = packed_dims(pw)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k_dim).astype(jnp.bfloat16)
    fn = get_packed_matmul(
        pw.kind,
        n_dim,
        k_dim,
        int(cfg.get("tile_n", TILE_V6E[0])),
        int(cfg.get("tile_k", TILE_V6E[1])),
        int(cfg.get("vmem_budget_bytes", VMEM_BUDGET_BYTES)),
        bool(cfg.get("use_pallas", True)),
    )
    y = fn(x2, pw.q, pw.scales, pw.codebook)
    return y.reshape(*lead, n_dim)


def _linear_dense(x: Any, w: Any) -> Any:
    """BF16 dense linear layer: x [..., K] times w [N, K]^T with FP32 accumulation."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    return _jax.lax.dot_general(
        x.astype(jnp.bfloat16), w.astype(jnp.bfloat16),
        (((x.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def rms_norm_jax(x: Any, weight: Any = None, eps: float = RMS_EPS,
                 out_dtype: str = "bf16") -> Any:
    """RMSNorm with FP32 statistics and optional learned scale."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    xf = x.astype(jnp.float32)
    ss = jnp.mean(xf * xf, axis=-1, keepdims=True)
    y = xf * _jax.lax.rsqrt(ss + jnp.float32(eps))
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(jnp.bfloat16) if out_dtype == "bf16" else y


def gelu_tanh_jnp(x: Any) -> Any:
    """Exact tanh-approximation GeGLU activation used by the C++ reference."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    xf = x.astype(jnp.float32)
    inner = jnp.float32(0.7978845608028654) * (xf + jnp.float32(0.044715) * xf * xf * xf)
    return (jnp.float32(0.5) * xf * (jnp.float32(1.0) + jnp.tanh(inner))).astype(jnp.float32)


# ---------------------------------------------------------------------------
# RoPE tables and application (host FP64 tables -> FP32)
# ---------------------------------------------------------------------------
def build_rope_tables_1d(max_pos: int, head_dim: int, base: float) -> Tuple[Any, Any]:
    """Precompute FP64->FP32 cos/sin tables [max_pos, head_dim/2] for 1D NeoX RoPE."""
    np = _require_numpy()
    half = head_dim // 2
    i = np.arange(half, dtype=np.float64)
    inv_f = 1.0 / np.power(float(base), (2.0 * i) / float(head_dim))
    pos = np.arange(int(max_pos), dtype=np.float64)[:, None]
    ang = pos * inv_f[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def build_rope_tables_2d(max_pos: int, head_dim: int, theta: float) -> Tuple[Any, Any]:
    """Precompute FP64->FP32 cos/sin tables [max_pos, head_dim/4] for 2D vision RoPE."""
    np = _require_numpy()
    half = head_dim // 2
    qtr = half // 2
    i = np.arange(qtr, dtype=np.float64)
    inv_f = 1.0 / np.power(float(theta), (2.0 * i) / float(half))
    pos = np.arange(int(max_pos), dtype=np.float64)[:, None]
    ang = pos * inv_f[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope_1d_jax(x: Any, cos: Any, sin: Any) -> Any:
    """Apply 1D NeoX RoPE to x [B, T, H, head_dim] using cos/sin [T, head_dim/2]."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    half = x.shape[-1] // 2
    xf = x.astype(jnp.float32)
    x0 = xf[..., :half]
    x1 = xf[..., half:]
    c = cos[None, :, None, :].astype(jnp.float32)
    s = sin[None, :, None, :].astype(jnp.float32)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return jnp.concatenate([y0, y1], axis=-1).astype(jnp.bfloat16)


def apply_rope_2d_jax(x: Any, cos_x: Any, sin_x: Any, cos_y: Any, sin_y: Any) -> Any:
    """Apply 2D vision RoPE to x [N, H, 64] with cos/sin [N, 16] for x and y grids."""
    _jax, jnp, _pl, _pltpu = _require_jax()
    half = x.shape[-1] // 2
    qtr = half // 2
    xf = x.astype(jnp.float32)
    x_lo = xf[..., :half]
    y_lo = xf[..., half:]
    cx = cos_x[:, None, :].astype(jnp.float32)
    sx = sin_x[:, None, :].astype(jnp.float32)
    cy = cos_y[:, None, :].astype(jnp.float32)
    sy = sin_y[:, None, :].astype(jnp.float32)
    a0 = x_lo[..., :qtr]
    a1 = x_lo[..., qtr:]
    b0 = y_lo[..., :qtr]
    b1 = y_lo[..., qtr:]
    xr = jnp.concatenate([a0 * cx - a1 * sx, a0 * sx + a1 * cx], axis=-1)
    yr = jnp.concatenate([b0 * cy - b1 * sy, b0 * sy + b1 * cy], axis=-1)
    return jnp.concatenate([xr, yr], axis=-1).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
def bidirectional_attention_jax(
    q: Any,
    k: Any,
    v: Any,
    is_swa: bool,
    key_mask: Any = None,
    chunk: int = 1024,
) -> Any:
    """Bidirectional GQA attention with scale = 1.0 (no 1/sqrt(d) scaling).

    ``q`` is [B, T, n_q, head_dim]; ``k`` / ``v`` are [B, T, n_kv, head_dim].
    Symmetric sliding-window masks ``|i - j| <= 512`` on SWA layers; global layers attend
    to all positions. ``key_mask`` [B, T] bool marks valid (non-padding) keys. Query chunks
    bound the FP32 score buffer. Returns [B, T, n_q * head_dim] BF16.
    """
    _jax, jnp, _pl, _pltpu = _require_jax()
    b, t, nq, _hd = q.shape
    nkv = k.shape[2]
    group = nq // nkv
    if group < 1:
        raise ValueError("n_q must be divisible by n_kv")
    kf = jnp.repeat(k.astype(jnp.float32), group, axis=2)
    vf = jnp.repeat(v.astype(jnp.float32), group, axis=2)
    qf = q.astype(jnp.float32)
    idx = jnp.arange(t, dtype=jnp.int32)
    if is_swa:
        band = jnp.abs(idx[:, None] - idx[None, :]) <= SWA_HALF_WINDOW
    else:
        band = jnp.ones((t, t), dtype=jnp.bool_)
    if key_mask is not None:
        mask = key_mask.astype(jnp.bool_)[:, None, :] & band[None, :, :]
    else:
        mask = jnp.broadcast_to(band[None, :, :], (b, t, t))
    outs = []
    for s in range(0, t, int(chunk)):
        e = min(t, s + int(chunk))
        qc = qf[:, s:e]
        scores = jnp.einsum("bqhd,bkhd->bhqk", qc, kf)
        m = mask[:, s:e, :][:, None, :, :]
        scores = jnp.where(m, scores, jnp.float32(-1e30))
        probs = _jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum("bhqk,bkhd->bqhd", probs, vf)
        outs.append(ctx)
    ctx = jnp.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
    return ctx.reshape(b, t, nq * q.shape[3]).astype(jnp.bfloat16)


def full_attention_jax(q: Any, k: Any, v: Any, chunk: int = 512) -> Any:
    """Full bidirectional vision attention with scale = 1.0.

    ``q`` / ``k`` / ``v`` are [N, heads, head_dim] (GQA not used in the vision tower).
    Returns [N, heads * head_dim] BF16.
    """
    _jax, jnp, _pl, _pltpu = _require_jax()
    n, heads, hd = q.shape
    qf = q.astype(jnp.float32)
    kf = k.astype(jnp.float32)
    vf = v.astype(jnp.float32)
    outs = []
    for s in range(0, n, int(chunk)):
        e = min(n, s + int(chunk))
        scores = jnp.einsum("qhd,khd->hqk", qf[s:e], kf)
        probs = _jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum("hqk,khd->qhd", probs, vf)
        outs.append(ctx)
    ctx = jnp.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
    return ctx.reshape(n, heads * hd).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Text / single-cell backbone forward (24L)
# ---------------------------------------------------------------------------
def text_forward_jax(
    token_ids: Any,
    weights: Dict[str, Any],
    cfg: Dict[str, Any],
    positions: Any = None,
    token_mask: Any = None,
    return_hidden: bool = False,
) -> Any:
    """Run the 24-layer BF16 text/single-cell backbone and return raw 768d embeddings.

    ``token_ids`` is [B, T] int32. ``positions`` is [T] int32 (defaults to 0..T-1).
    ``token_mask`` is [B, T] bool marking valid tokens (padding keys are masked in
    attention and excluded from mean pooling). ``weights`` is the dictionary assembled by
    ``eg_tpu_engine.TpuEngine``: token table, output projection/norm, PLE projection,
    per-layer norms and packed matmuls, plus RoPE tables and the ``cfg`` tile policy.
    Returns BF16 [B, 768]; Matryoshka slicing and FP64 L2 normalization are performed on
    the host by ``matryoshka_shells_fp64``.
    """
    _jax, jnp, _pl, _pltpu = _require_jax()
    ids = token_ids.astype(jnp.int32)
    b, t = ids.shape
    if positions is None:
        positions = jnp.arange(t, dtype=jnp.int32)
    if token_mask is None:
        token_mask = jnp.ones((b, t), dtype=jnp.bool_)
    emb = weights["token_embd"][ids].astype(jnp.float32) * jnp.float32(math.sqrt(TEXT_HIDDEN))
    h = emb.astype(jnp.bfloat16)

    # Per-Layer Embeddings (PLE): computed once from the initial token embeddings.
    ple = _linear_packed(h, weights["per_layer_model_proj"], cfg).astype(jnp.float32)
    ple = ple * jnp.float32(1.0 / math.sqrt(TEXT_HIDDEN))
    ple = ple.reshape(b, t, TEXT_LAYERS, TEXT_PLE_DIM)
    ple = rms_norm_jax(ple, weights["per_layer_proj_norm"], out_dtype="bf16")

    rope_swa_cos, rope_swa_sin = weights["rope_swa_cos"], weights["rope_swa_sin"]
    rope_full_cos, rope_full_sin = weights["rope_full_cos"], weights["rope_full_sin"]

    for l in range(TEXT_LAYERS):
        layer = weights["layers"][l]
        swa = SWA_PATTERN[l]
        nkv = N_KV_HEADS[l]
        hd = HEAD_DIM_SWA if swa else HEAD_DIM_FULL
        qd = TEXT_Q_HEADS * hd

        xn = rms_norm_jax(h, layer["attn_norm"])
        q = _linear_packed(xn, layer["attn_q"], cfg).reshape(b, t, TEXT_Q_HEADS, hd)
        k = _linear_packed(xn, layer["attn_k"], cfg).reshape(b, t, nkv, hd)
        v = _linear_packed(xn, layer["attn_v"], cfg).reshape(b, t, nkv, hd)
        q = rms_norm_jax(q, layer["attn_q_norm"])
        k = rms_norm_jax(k, layer["attn_k_norm"])
        v = rms_norm_jax(v, None)
        if swa:
            cos = rope_swa_cos[positions]
            sin = rope_swa_sin[positions]
        else:
            cos = rope_full_cos[positions]
            sin = rope_full_sin[positions]
        q = apply_rope_1d_jax(q, cos, sin)
        k = apply_rope_1d_jax(k, cos, sin)
        ctx = bidirectional_attention_jax(q, k, v, swa, token_mask)
        o = _linear_packed(ctx, layer["attn_output"], cfg)
        o = rms_norm_jax(o, layer["post_attention_norm"])
        h = (h.astype(jnp.float32) + o.astype(jnp.float32)).astype(jnp.bfloat16)

        xn2 = rms_norm_jax(h, layer["ffn_norm"])
        gate = _linear_packed(xn2, layer["ffn_gate"], cfg)
        up = _linear_packed(xn2, layer["ffn_up"], cfg)
        act = (gelu_tanh_jnp(gate) * up.astype(jnp.float32)).astype(jnp.bfloat16)
        down = _linear_packed(act, layer["ffn_down"], cfg)
        down = rms_norm_jax(down, layer["post_ffw_norm"])
        h = (h.astype(jnp.float32) + down.astype(jnp.float32)).astype(jnp.bfloat16)

        pg = _linear_packed(h, layer["inp_gate"], cfg)
        pg = (gelu_tanh_jnp(pg) * ple[:, :, l, :].astype(jnp.float32)).astype(jnp.bfloat16)
        pp = _linear_packed(pg, layer["proj"], cfg)
        pp = rms_norm_jax(pp, layer["post_norm"])
        lscale = layer["layer_output_scale"].astype(jnp.float32)
        h = ((h.astype(jnp.float32) + pp.astype(jnp.float32)) * lscale).astype(jnp.bfloat16)

    hn = rms_norm_jax(h, weights["output_norm"], out_dtype="float32")
    maskf = token_mask.astype(jnp.float32)[:, :, None]
    denom = jnp.maximum(jnp.sum(maskf, axis=1), jnp.float32(1.0))
    pooled = jnp.sum(hn * maskf, axis=1) / denom
    raw = _linear_dense(pooled, weights["output"]).astype(jnp.float32)
    if return_hidden:
        return raw, h
    return raw


# ---------------------------------------------------------------------------
# Vision preprocessing (aspect-preserving 560-soft-token grid)
# ---------------------------------------------------------------------------
def select_vision_grid(
    width: int,
    height: int,
    max_soft_tokens: int = VISION_MAX_SOFT_TOKENS,
    patch_size: int = VISION_PATCH,
    merge_size: int = VISION_MERGE,
) -> Dict[str, int]:
    """Select an aspect-preserving soft-token grid with ``gx * gy <= max_soft_tokens``.

    Exact port of ``eg::prepare_gemma4v_image`` in the bare-metal repository: score is
    ``tokens / max_soft_tokens - 2.5 * |log((gx / gy) / aspect)|`` with a deterministic
    scan order. The default budget is ``560`` soft tokens (clamped to ``[70, 1120]``).
    Returns grid dimensions, resized image size (multiples of 48), patch grid and soft
    token count.
    """
    max_soft_tokens = max(VISION_MIN_SOFT_TOKENS, min(VISION_MAX_SOFT_TOKENS_CLAMP, int(max_soft_tokens)))
    unit = int(patch_size) * int(merge_size)
    aspect = float(width) / float(max(1, int(height)))
    best_gx, best_gy = 1, 1
    best_score = -1e18
    for gy in range(1, max_soft_tokens + 1):
        gx_max = max_soft_tokens // gy
        if gx_max < 1:
            break
        gx_ideal = max(1, min(gx_max, int(round(float(gy) * aspect))))
        for gx in range(max(1, gx_ideal - 1), min(gx_max, gx_ideal + 1) + 1):
            toks = gx * gy
            ratio_err = abs(math.log((float(gx) / float(gy)) / aspect))
            score = float(toks) / float(max_soft_tokens) - 2.5 * ratio_err
            if score > best_score:
                best_score = score
                best_gx, best_gy = gx, gy
    out_w = best_gx * unit
    out_h = best_gy * unit
    return {
        "gx": best_gx,
        "gy": best_gy,
        "soft_tokens": best_gx * best_gy,
        "out_width": out_w,
        "out_height": out_h,
        "patches_x": out_w // int(patch_size),
        "patches_y": out_h // int(patch_size),
        "unit": unit,
        "patch_size": int(patch_size),
        "merge_size": int(merge_size),
    }


def _cubic_weight_np(x: Any) -> Any:
    np = _require_numpy()
    a = -0.5
    ax = np.abs(x)
    w1 = ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    w2 = ((a * ax - 5.0 * a) * ax + 8.0 * a) * ax - 4.0 * a
    return np.where(ax <= 1.0, w1, np.where(ax < 2.0, w2, 0.0))


def _bicubic_axis_matrix(in_len: int, out_len: int) -> Any:
    """Return [out_len, in_len] Catmull-Rom (a=-0.5) resampling matrix, edge-clamped."""
    np = _require_numpy()
    scale = float(in_len) / float(out_len)
    mat = np.zeros((out_len, in_len), dtype=np.float64)
    for o in range(out_len):
        s = (float(o) + 0.5) * scale - 0.5
        i0 = int(math.floor(s))
        idx = [max(0, min(in_len - 1, i0 + k - 1)) for k in range(4)]
        w = _cubic_weight_np(np.array([s - float(i0 + k - 1) for k in range(4)], dtype=np.float64))
        w = w / np.sum(w)
        for k in range(4):
            mat[o, idx[k]] += w[k]
    return mat.astype(np.float32)


def prepare_vision_input_np(
    rgb_u8: Any,
    max_soft_tokens: int = VISION_MAX_SOFT_TOKENS,
) -> Dict[str, Any]:
    """Resize an RGB8 image with aspect-preserving bicubic sampling and extract patches.

    ``rgb_u8`` is [H, W, 3] uint8. Output CHW values are ``2 * (pixel / 255) - 1`` in
    ``[-1, 1]``. Patch order is y-major (``p = gy * patches_x + gx``), features are
    ``(channel, ky, kx)`` matching ``v.patch_embd.weight`` [768, 3, 16, 16].
    """
    np = _require_numpy()
    img = np.asarray(rgb_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected RGB image [H, W, 3]")
    h, w, _ = img.shape
    grid = select_vision_grid(w, h, max_soft_tokens=max_soft_tokens)
    out_w, out_h = grid["out_width"], grid["out_height"]
    wy = _bicubic_axis_matrix(h, out_h)
    wx = _bicubic_axis_matrix(w, out_w)
    chw = np.empty((3, out_h, out_w), dtype=np.float32)
    for c in range(3):
        resized = wy @ img[:, :, c].astype(np.float32) @ wx.T
        v01 = np.clip(resized / 255.0, 0.0, 1.0)
        chw[c] = 2.0 * v01 - 1.0
    px, py = grid["patches_x"], grid["patches_y"]
    p = grid["patch_size"]
    patches = np.empty((px * py, 3 * p * p), dtype=np.float32)
    gx_list = []
    gy_list = []
    for gy in range(py):
        for gx in range(px):
            idx = gy * px + gx
            patches[idx] = chw[:, gy * p:(gy + 1) * p, gx * p:(gx + 1) * p].reshape(-1)
            gx_list.append(gx)
            gy_list.append(gy)
    return {
        "grid": grid,
        "chw_norm": chw,
        "patches": patches,
        "gx": np.asarray(gx_list, dtype=np.int32),
        "gy": np.asarray(gy_list, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Vision encoder forward (16L)
# ---------------------------------------------------------------------------
def vision_forward_jax(
    patches: Any,
    gx: Any,
    gy: Any,
    grid: Dict[str, int],
    weights: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Any:
    """Run the 16-layer BF16 vision tower and return [soft_tokens, 512] soft tokens.

    ``patches`` is [Np, 3*16*16] float32; ``gx`` / ``gy`` are [Np] int32 patch grid
    coordinates; ``grid`` is the output of ``select_vision_grid``. ``weights`` carries
    ``v_patch_embd`` [768, 3, 16, 16], ``v_pos_embd`` [2, 10240, 768], the 16 vision layer
    dictionaries, ``mm_input_proj`` (HLUT4 [512, 768]), and 2D RoPE cos/sin tables.
    """
    _jax, jnp, _pl, _pltpu = _require_jax()
    n = int(patches.shape[0])
    gx = gx.astype(jnp.int32)
    gy = gy.astype(jnp.int32)
    w_patch = weights["v_patch_embd"].reshape(VISION_DIM, -1).astype(jnp.float32)
    h = jnp.matmul(patches.astype(jnp.float32), jnp.transpose(w_patch, (1, 0)))
    pos = weights["v_pos_embd"].astype(jnp.float32)
    h = h + pos[0][gx] + pos[1][gy]
    h = h.astype(jnp.bfloat16)

    rope_cos = weights["v_rope_cos"]
    rope_sin = weights["v_rope_sin"]
    cos_x = rope_cos[gx]
    sin_x = rope_sin[gx]
    cos_y = rope_cos[gy]
    sin_y = rope_sin[gy]

    for l in range(VISION_LAYERS):
        layer = weights["layers"][l]
        xn = rms_norm_jax(h, layer["ln1"])
        q = _linear_packed(xn, layer["attn_q"], cfg).reshape(n, VISION_HEADS, VISION_HEAD_DIM)
        k = _linear_packed(xn, layer["attn_k"], cfg).reshape(n, VISION_HEADS, VISION_HEAD_DIM)
        v = _linear_packed(xn, layer["attn_v"], cfg).reshape(n, VISION_HEADS, VISION_HEAD_DIM)
        q = rms_norm_jax(q, layer["attn_q_norm"])
        k = rms_norm_jax(k, layer["attn_k_norm"])
        v = rms_norm_jax(v, None)
        q = apply_rope_2d_jax(q, cos_x, sin_x, cos_y, sin_y)
        k = apply_rope_2d_jax(k, cos_x, sin_x, cos_y, sin_y)
        ctx = full_attention_jax(q, k, v)
        o = _linear_packed(ctx, layer["attn_out"], cfg)
        o = rms_norm_jax(o, layer["attn_post_norm"])
        h = (h.astype(jnp.float32) + o.astype(jnp.float32)).astype(jnp.bfloat16)

        xn2 = rms_norm_jax(h, layer["ln2"])
        gate = _linear_packed(xn2, layer["ffn_gate"], cfg)
        up = _linear_packed(xn2, layer["ffn_up"], cfg)
        act = (gelu_tanh_jnp(gate) * up.astype(jnp.float32)).astype(jnp.bfloat16)
        down = _linear_packed(act, layer["ffn_down"], cfg)
        down = rms_norm_jax(down, layer["ffn_post_norm"])
        h = (h.astype(jnp.float32) + down.astype(jnp.float32)).astype(jnp.bfloat16)

    # Gemma4VisionPooler: 3x3 spatial average, scale by sqrt(768), parameter-free RMSNorm,
    # then mm.input_projection [768 -> 512].
    px, py = int(grid["patches_x"]), int(grid["patches_y"])
    gx_n, gy_n = int(grid["gx"]), int(grid["gy"])
    m = int(grid["merge_size"])
    pooled = h.astype(jnp.float32).reshape(gy_n, m, gx_n, m, VISION_DIM)
    pooled = jnp.mean(pooled, axis=(1, 3)) * jnp.float32(math.sqrt(float(VISION_DIM)))
    pooled = rms_norm_jax(pooled, None, out_dtype="bf16").reshape(gx_n * gy_n, VISION_DIM)
    soft = _linear_packed(pooled, weights["mm_input_proj"], cfg)
    if (px != gx_n * m) or (py != gy_n * m) or (n != px * py):
        raise ValueError("vision patch grid does not match soft-token grid")
    return soft.astype(jnp.float32)


def insert_vision_soft_tokens_jax(
    token_ids: Any,
    soft_tokens: Any,
    weights: Dict[str, Any],
) -> Any:
    """Build the text input sequence with vision soft tokens spliced at ``<|image|>``.

    Text tokens are embedded via ``token_embd`` and scaled by ``sqrt(512)``; vision soft
    tokens are inserted unscaled between ``<|image|>`` and ``<|image|>`` markers, matching
    the bare-metal multimodal path. Returns [1, T, 512] BF16 and a validity mask.
    """
    _jax, jnp, _pl, _pltpu = _require_jax()
    ids = [int(x) for x in _np.asarray(token_ids).reshape(-1).tolist()]
    emb_table = weights["token_embd"]
    pieces = []
    mask = []
    img_i = 0
    for tid in ids:
        if tid == IMAGE_TOK_ID and soft_tokens is not None and img_i < int(soft_tokens.shape[0]):
            pieces.append(emb_table[jnp.int32(IMAGE_BEG_ID)].astype(jnp.float32) * jnp.float32(math.sqrt(TEXT_HIDDEN)))
            mask.append(True)
            st = soft_tokens[img_i]
            pieces.append(st.astype(jnp.float32))
            mask.extend([True] * int(st.shape[0]))
            pieces.append(emb_table[jnp.int32(IMAGE_END_ID)].astype(jnp.float32) * jnp.float32(math.sqrt(TEXT_HIDDEN)))
            mask.append(True)
            img_i += 1
        else:
            pieces.append(emb_table[jnp.int32(tid)].astype(jnp.float32) * jnp.float32(math.sqrt(TEXT_HIDDEN)))
            mask.append(True)
    h = jnp.stack(pieces, axis=0).astype(jnp.bfloat16)[None, :, :]
    return h, jnp.asarray(mask, dtype=jnp.bool_)[None, :]


# ---------------------------------------------------------------------------
# Matryoshka shells + FP64 L2 normalization + hard 128d rejection
# ---------------------------------------------------------------------------
def validate_mrl_dim(dim: int) -> int:
    """Fail-closed validation of a Matryoshka output dimension."""
    d = int(dim)
    if d in REJECTED_MRL_DIMS or d not in MRL_SHELLS:
        raise UntrainedMatryoshkaDimError(
            "untrained_matryoshka_dim: %d (allowed trained shells: 768, 512, 256; 128 rejected)" % d
        )
    return d


def l2_normalize_fp64(v: Any) -> Any:
    """L2-normalize vectors in FP64 with IEEE -0.0 canonicalization."""
    np = _require_numpy()
    a = np.asarray(v, dtype=np.float64).copy()
    a[a == 0.0] = 0.0
    norm = np.sqrt(np.sum(a * a, axis=-1, keepdims=True))
    safe = np.where(norm > 1e-12, norm, 1.0)
    out = a / safe
    out[np.abs(out) == 0.0] = 0.0
    return out


def matryoshka_shells_fp64(raw768: Any) -> Dict[int, Any]:
    """Slice raw 768d embeddings into trained shells and L2-normalize each in FP64.

    Accepts [768] or [B, 768]. Returns ``{768: [...], 512: [...], 256: [...]}`` with
    shapes matching the input batch dimension. ``128`` is never produced.
    """
    np = _require_numpy()
    a = np.asarray(raw768, dtype=np.float64)
    if a.shape[-1] != TEXT_OUT_DIM:
        raise ValueError("raw embedding must have last dimension 768")
    out: Dict[int, Any] = {}
    for d in MRL_SHELLS:
        v = a[..., :d].copy()
        v[v == 0.0] = 0.0
        out[d] = l2_normalize_fp64(v)
    return out


# ---------------------------------------------------------------------------
# Offline self-tests
# ---------------------------------------------------------------------------
def run_offline_self_test() -> Dict[str, Any]:
    """Run NumPy-only checks: WHT isometry, sign words, dequant round-trip, MRL, 560 grid."""
    np = _require_numpy()
    report: Dict[str, Any] = {"scope": "offline_cpu_numpy_only", "tests": {}, "ok": True}

    # 1. SplitMix64 sign words must match the C++ implementation exactly.
    expected_words = {
        (0, 0): 0x75BF403BB8BC0377,
        (0, 1): 0x7829DF1A76634A09,
        (1, 0): 0x7F28634829B04C7A,
        (1, 1): 0xD03DA0C90DB12C43,
        (2, 0): 0x7476BBEED2D4AE20,
        (3, 0): 0x9BD5BCBD2AD4AB36,
    }
    words_ok = all(eg_wht_sign_word(cb, hi) == w for (cb, hi), w in expected_words.items())
    report["tests"]["sign_words_match_cpp"] = {"ok": bool(words_ok), "expected": len(expected_words)}

    # 2. WHT128 orthogonality and inverse round-trip.
    H = make_wht128_matrix() / math.sqrt(128.0)
    ortho_err = float(np.max(np.abs(H @ H.T - np.eye(128))))
    rng = np.random.default_rng(20261217)
    x = rng.standard_normal((4, 3, 128)).astype(np.float64)
    y = wht128_signed_np(x)
    z = iwht128_signed_np(y)
    roundtrip_err = float(np.max(np.abs(z - x)))
    s0 = wht128_sign_vector(0).astype(np.float64)
    # Row-batch convention: each row is a column vector transformed as y = H D x, so the
    # matrix acting on the right of a row-batch is D H; for X = I the output is diag(s) H.
    mat_err = float(np.max(np.abs(wht128_signed_np(np.eye(128)) - (s0[:, None] * H))))
    wht_ok = ortho_err < 1e-12 and roundtrip_err < 1e-12 and mat_err < 1e-12
    report["tests"]["wht128_isometry"] = {
        "ok": bool(wht_ok),
        "orthogonality_max_abs_err": ortho_err,
        "inverse_roundtrip_max_abs_err": roundtrip_err,
        "forward_matrix_max_abs_err": mat_err,
        "kappa2": 1.0,
    }

    # 3. Packed-format decode and inverse-transform round-trips.
    sc_one = np.full((8, 8), 0x3F80, dtype=np.uint16)  # BF16 1.0
    q8 = rng.integers(-127, 128, size=(8, 256)).astype(np.int8)
    w_rot_q8 = dequant_rotated_np("q8", q8, sc_one)
    q8_exact_err = float(np.max(np.abs(w_rot_q8 - q8.astype(np.float32))))
    back = wht128_signed_np(iwht128_signed_np(w_rot_q8))
    q8_roundtrip_err = float(np.max(np.abs(back - w_rot_q8)))
    report["tests"]["q8_decode"] = {
        "ok": bool(q8_exact_err == 0.0 and q8_roundtrip_err < 1e-9),
        "decode_max_abs_err": q8_exact_err,
        "iwht_wht_roundtrip_max_abs_err": q8_roundtrip_err,
    }

    n6, k6 = 4, 256
    vals6 = rng.integers(0, 64, size=(n6, k6)).astype(np.uint32)
    v6 = vals6.reshape(n6, k6 // 4, 4)
    w32 = v6[:, :, 0] | (v6[:, :, 1] << 6) | (v6[:, :, 2] << 12) | (v6[:, :, 3] << 18)
    packed6 = np.stack([w32 & 0xFF, (w32 >> 8) & 0xFF, (w32 >> 16) & 0xFF], axis=-1)
    packed6 = packed6.astype(np.uint8).reshape(n6, k6 * 3 // 4)
    sc6 = np.full((n6, k6 // 64), 0x3F80, dtype=np.uint16)
    dec6 = dequant_rotated_np("hlut6", packed6, sc6)
    exp6 = (vals6.astype(np.float32) - 32.0)
    err6 = float(np.max(np.abs(dec6 - exp6)))
    report["tests"]["hlut6_decode"] = {"ok": bool(err6 == 0.0), "decode_max_abs_err": err6}

    n4, k4 = 4, 256
    nib = rng.integers(0, 256, size=(n4, k4 // 2)).astype(np.uint8)
    cb = (np.arange(16, dtype=np.float32) - 7.5).astype(np.float32)
    sc4 = np.full((n4, k4 // 32), 0x3F80, dtype=np.uint16)
    dec4 = dequant_rotated_np("hlut4", nib, sc4, cb)
    exp4 = np.stack([cb[nib & 0x0F], cb[(nib >> 4) & 0x0F]], axis=-1).reshape(n4, k4)
    err4 = float(np.max(np.abs(dec4 - exp4)))
    report["tests"]["hlut4_decode"] = {"ok": bool(err4 == 0.0), "decode_max_abs_err": err4}

    # 4. Matryoshka shells, FP64 L2 normalization and hard 128d rejection.
    raw = rng.standard_normal(768).astype(np.float64) * 1.0e4
    raw[0] = -0.0
    raw[17] = 0.0
    shells = matryoshka_shells_fp64(raw)
    norm_errs = {}
    for d in MRL_SHELLS:
        norm_errs[str(d)] = float(abs(np.linalg.norm(shells[d]) - 1.0))
    neg_zero_ok = bool(not np.signbit(shells[768][0]) and not np.signbit(shells[768][17]))
    rejected = False
    try:
        validate_mrl_dim(128)
    except UntrainedMatryoshkaDimError:
        rejected = True
    trained_ok = all(validate_mrl_dim(d) == d for d in MRL_SHELLS)
    mrl_ok = max(norm_errs.values()) < 1e-12 and neg_zero_ok and rejected and trained_ok
    report["tests"]["matryoshka_fp64"] = {
        "ok": bool(mrl_ok),
        "shell_norm_abs_err": norm_errs,
        "neg_zero_canonicalized": neg_zero_ok,
        "dim_128_rejected": rejected,
        "trained_dims_accepted": trained_ok,
    }

    # 5. Aspect-preserving vision grid with the 560 soft-token budget.
    grids = {}
    grid_ok = True
    for name, (w, h) in {
        "square_224": (224, 224),
        "wide_1200x400": (1200, 400),
        "tall_400x1200": (400, 1200),
        "landscape_1024x768": (1024, 768),
    }.items():
        g = select_vision_grid(w, h, max_soft_tokens=VISION_MAX_SOFT_TOKENS)
        aspect = float(w) / float(h)
        ratio_err = abs(math.log((float(g["gx"]) / float(g["gy"])) / aspect))
        grids[name] = {
            "gx": g["gx"], "gy": g["gy"], "soft_tokens": g["soft_tokens"],
            "out_width": g["out_width"], "out_height": g["out_height"],
            "aspect_log_error": ratio_err,
        }
        if g["soft_tokens"] > VISION_MAX_SOFT_TOKENS or g["soft_tokens"] < VISION_MIN_SOFT_TOKENS:
            grid_ok = False
        if g["out_width"] % 48 != 0 or g["out_height"] % 48 != 0:
            grid_ok = False
        if ratio_err > 0.05:
            grid_ok = False
    report["tests"]["vision_grid_560"] = {"ok": bool(grid_ok), "grids": grids}

    # 6. VMEM tile budgets.
    v6_bytes = assert_vmem_budget(256, 256, 256, VMEM_BUDGET_BYTES)
    v5_bytes = assert_vmem_budget(128, 128, 128, V5E_VMEM_BUDGET_BYTES)
    vmem_ok = v6_bytes <= VMEM_BUDGET_BYTES and v5_bytes <= V5E_VMEM_BUDGET_BYTES
    report["tests"]["vmem_budget"] = {
        "ok": bool(vmem_ok),
        "v6e_256x256_tile_bytes": v6_bytes,
        "v6e_budget_bytes": VMEM_BUDGET_BYTES,
        "v5e_128x128_tile_bytes": v5_bytes,
        "v5e_budget_bytes": V5E_VMEM_BUDGET_BYTES,
    }

    # 7. Profile detection must work with or without JAX.
    prof = detect_tpu_profile()
    report["tests"]["profile_detection"] = {
        "ok": True,
        "jax_available": prof["jax_available"],
        "platform": prof["platform"],
        "device_kind": prof["device_kind"],
    }

    # 8. Synthetic image preprocessing path.
    img = rng.integers(0, 256, size=(224, 224, 3)).astype(np.uint8)
    prep = prepare_vision_input_np(img, max_soft_tokens=VISION_MAX_SOFT_TOKENS)
    patch_ok = (prep["patches"].shape[0] == prep["grid"]["patches_x"] * prep["grid"]["patches_y"]
                and prep["patches"].shape[1] == 3 * 16 * 16
                and float(np.min(prep["chw_norm"])) >= -1.0
                and float(np.max(prep["chw_norm"])) <= 1.0)
    report["tests"]["vision_preprocess"] = {
        "ok": bool(patch_ok),
        "patches_shape": list(prep["patches"].shape),
        "chw_shape": list(prep["chw_norm"].shape),
        "soft_tokens": prep["grid"]["soft_tokens"],
    }

    report["ok"] = all(bool(t.get("ok", False)) for t in report["tests"].values())
    return report


def run_jax_self_test() -> Dict[str, Any]:
    """Run JAX/Pallas kernel parity checks when JAX is installed (otherwise report skip)."""
    if not HAVE_JAX:
        return {"scope": "jax_kernel_self_test", "jax_available": False, "skipped": True, "ok": True}
    np = _require_numpy()
    jax, jnp, _pl, _pltpu = _require_jax()
    prof = detect_tpu_profile()
    report: Dict[str, Any] = {
        "scope": "jax_kernel_self_test",
        "jax_available": True,
        "jax_version": prof["jax_version"],
        "platform": prof["platform"],
        "device_kind": prof["device_kind"],
        "tests": {},
        "ok": True,
    }
    rng = np.random.default_rng(4242)

    # Activation WHT parity vs NumPy.
    x_np = rng.standard_normal((8, 256)).astype(np.float32)
    signs = _get_sign_table_jax(256)
    yj = np.asarray(_rotate_activation_jax(jnp.asarray(x_np, dtype=jnp.bfloat16), signs), dtype=np.float32)
    yn = wht128_signed_np(x_np).astype(np.float32)
    denom = float(np.linalg.norm(yn) * np.linalg.norm(yj)) + 1e-30
    wht_cos = float(np.dot(yn.ravel().astype(np.float64), yj.ravel().astype(np.float64)) / denom)
    report["tests"]["wht128_activation_parity"] = {"ok": wht_cos >= 0.9999, "cosine_vs_numpy": wht_cos}

    # Packed matmul parity (Pallas on TPU, XLA fallback elsewhere) vs NumPy rotated-domain reference.
    tile_n, tile_k = prof["tile_n"], prof["tile_k"]
    vmem = prof["vmem_budget_bytes"]
    use_pallas = bool(prof["is_v6e"] or prof["is_v5e"])
    tests = {}
    for kind in ("q8", "hlut6", "hlut4"):
        n_dim, k_dim, m_dim = 128, 256, 8
        x = rng.standard_normal((m_dim, k_dim)).astype(np.float32)
        if kind == "q8":
            q = rng.integers(-127, 128, size=(n_dim, k_dim)).astype(np.int8)
            sc = np.full((n_dim, k_dim // Q8_GROUP), 0x3F80, dtype=np.uint16)
            cb = None
        elif kind == "hlut6":
            kk = k_dim // 4
            vv = rng.integers(0, 64, size=(n_dim, kk, 4)).astype(np.uint32)
            w32 = vv[:, :, 0] | (vv[:, :, 1] << 6) | (vv[:, :, 2] << 12) | (vv[:, :, 3] << 18)
            q = np.stack([w32 & 0xFF, (w32 >> 8) & 0xFF, (w32 >> 16) & 0xFF], axis=-1)
            q = q.astype(np.uint8).reshape(n_dim, k_dim * 3 // 4)
            sc = np.full((n_dim, k_dim // HLUT6_GROUP), 0x3F80, dtype=np.uint16)
            cb = None
        else:
            q = rng.integers(0, 256, size=(n_dim, k_dim // 2)).astype(np.uint8)
            sc = np.full((n_dim, k_dim // HLUT4_GROUP), 0x3F80, dtype=np.uint16)
            cb = (np.arange(16, dtype=np.float32) - 7.5).astype(np.float32)
        w_rot = dequant_rotated_np(kind, q, sc, cb)
        ref = wht128_signed_np(x.astype(np.float32)).astype(np.float32) @ w_rot.T
        fn = get_packed_matmul(kind, n_dim, k_dim, tile_n, tile_k, vmem, use_pallas=use_pallas)
        got = np.asarray(fn(jnp.asarray(x, dtype=jnp.bfloat16), jnp.asarray(q),
                            jnp.asarray(sc), None if cb is None else jnp.asarray(cb)), dtype=np.float32)
        denom = float(np.linalg.norm(ref) * np.linalg.norm(got)) + 1e-30
        cos = float(np.dot(ref.ravel().astype(np.float64), got.ravel().astype(np.float64)) / denom)
        tests[kind] = {"ok": cos >= 0.995, "cosine_vs_numpy": cos, "use_pallas": use_pallas}
    report["tests"]["packed_matmul_parity"] = tests

    # RMSNorm and RoPE parity vs NumPy.
    x = rng.standard_normal((2, 5, 4, 64)).astype(np.float32)
    w = (1.0 + 0.1 * rng.standard_normal(64)).astype(np.float32)
    yj = np.asarray(rms_norm_jax(jnp.asarray(x, dtype=jnp.bfloat16), jnp.asarray(w)), dtype=np.float32)
    xf = x.astype(np.float32)
    yn = (xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + RMS_EPS) * w).astype(np.float32)
    denom = float(np.linalg.norm(yn) * np.linalg.norm(yj)) + 1e-30
    rms_cos = float(np.dot(yn.ravel().astype(np.float64), yj.ravel().astype(np.float64)) / denom)
    report["tests"]["rmsnorm_parity"] = {"ok": rms_cos >= 0.9999, "cosine_vs_numpy": rms_cos}

    cos_tab, sin_tab = build_rope_tables_1d(16, 64, 10000.0)
    cos_j = jnp.asarray(cos_tab[:5])
    sin_j = jnp.asarray(sin_tab[:5])
    q = rng.standard_normal((1, 5, 4, 64)).astype(np.float32)
    yj = np.asarray(apply_rope_1d_jax(jnp.asarray(q, dtype=jnp.bfloat16), cos_j, sin_j), dtype=np.float32)
    half = 32
    q0 = q[..., :half]
    q1 = q[..., half:]
    c = cos_tab[:5][None, :, None, :]
    s = sin_tab[:5][None, :, None, :]
    yn = np.concatenate([q0 * c - q1 * s, q0 * s + q1 * c], axis=-1).astype(np.float32)
    denom = float(np.linalg.norm(yn) * np.linalg.norm(yj)) + 1e-30
    rope_cos = float(np.dot(yn.ravel().astype(np.float64), yj.ravel().astype(np.float64)) / denom)
    report["tests"]["rope_parity"] = {"ok": rope_cos >= 0.9999, "cosine_vs_numpy": rope_cos}

    report["ok"] = all(bool(t.get("ok", False)) for t in report["tests"].values())
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: profile detection and offline/JAX self-tests."""
    ap = argparse.ArgumentParser(description="EmbeddingGemma-Biomed TPU Pallas v6e/v5e module")
    ap.add_argument("--profile", action="store_true", help="print the detected TPU profile")
    ap.add_argument("--self-test-offline", action="store_true", help="run NumPy-only offline checks")
    ap.add_argument("--self-test-jax", action="store_true", help="run JAX/Pallas kernel parity checks")
    ap.add_argument("--json-out", default="", help="optional path for the JSON report")
    args = ap.parse_args(argv)

    if args.self_test_offline:
        report = run_offline_self_test()
    elif args.self_test_jax:
        report = run_jax_self_test()
    else:
        report = detect_tpu_profile()
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if isinstance(report, dict) and report.get("ok") is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
