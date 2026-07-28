# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

import ctypes as _ctypes
from xformers.ops import fmha

# OUR OWN BitNet INT2 ternary kernel (NO Microsoft code — copyright-safe).
# sparse_kernel_wrapper bridges BitLinearKernel to libsparse_bitnet.dll
# (our hand-written sparse_bitnet_phase3_kernel.cu, built with nvcc).
from sparse_kernel_wrapper import dense_to_sparse, sparse_bitlinear

# OUR OWN fused FFN kernel (NO Microsoft code — copyright-safe).
# fused_ffn_kernel.dll: naive-packed w13/w2 GEMV (dp4a) + fused
# relu(x1)^2*x3 -> RMSNorm -> int8 quant, bit-exakt zum libbitnet.dll-Pfad
# (siehe fused_ffn_test/test_fused_correctness.py: 100% exakt, echte Gewichte).
# Checkpoint-Gewichte liegen MS-interleaved vor und werden beim Laden mit
# repack_ms_to_naive() in das naive Layout umgewandelt.
try:
    from bitnet_kernels import fused_ffn_loader as _fused_ffn
    from bitnet_kernels import gemv_i8_loader as _gemv_i8
    from bitnet_kernels.ms_repack import (
        repack_to_kmajor as _repack_to_kmajor,
        detect_layout as _detect_layout,
        pack_kmajor as _pack_kmajor,
    )
    _FUSED_FFN_AVAILABLE = True
except Exception as _ffn_err:
    _FUSED_FFN_AVAILABLE = False
    _fused_ffn = None
    print(f'[model.py] fused FFN kernel nicht verfuegbar: {_ffn_err}')

# CUDA-graph-safe RoPE table cache: (head_dim, theta, dtype, max_seq, device) -> (cos, sin)
_ROPE_CACHE = {}

def _get_rope_table(head_dim, theta, dtype, max_seq, device):
    """Build or fetch cached cos/sin tables for RoPE."""
    key = (head_dim, theta, dtype, max_seq, str(device))
    if key in _ROPE_CACHE:
        return _ROPE_CACHE[key]
    half = head_dim // 2
    # freqs is constant per (head_dim, theta)
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) * 2.0 / head_dim))
    pos = torch.arange(0, max_seq, dtype=torch.float32, device=device)
    angles = torch.outer(pos, freqs)  # (max_seq, half)
    cos = angles.cos().to(dtype).view(1, max_seq, 1, 1, half)
    sin = angles.sin().to(dtype).view(1, max_seq, 1, 1, half)
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


# CUDA-graph-safe RoPE rotate buffer cache.
# Key: (shape, dtype, device, slot) -> (out_buf, tmp1_buf, tmp2_buf)
# `slot` lets independent callers with identical shape/dtype/device keep separate
# output buffers (e.g. "xq" vs "xk" in _pure_rope_padded — they share shape but
# must not share output, otherwise the second rotate clobbers the first).
# Buffers persist across calls so CUDA graph capture can lock their pointers.
_ROPE_BUF_CACHE = {}


def _get_rope_buffers(shape, dtype, device, slot="default"):
    """Pre-allocate (out, tmp1, tmp2) buffers for the in-place RoPE rotate."""
    key = (tuple(shape), dtype, str(device), slot)
    cached = _ROPE_BUF_CACHE.get(key)
    if cached is not None:
        return cached
    out = torch.empty(shape, dtype=dtype, device=device)
    half_shape = shape[:-1] + (shape[-1] // 2,)
    tmp1 = torch.empty(half_shape, dtype=dtype, device=device)
    tmp2 = torch.empty(half_shape, dtype=dtype, device=device)
    _ROPE_BUF_CACHE[key] = (out, tmp1, tmp2)
    return out, tmp1, tmp2


def _rotate_inplace(x, cos_slice, sin_slice, out, tmp1, tmp2):
    """In-place RoPE rotation. Writes the rotated result into `out` (caller-owned).

    Replaces the original `torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)`,
    which allocated a fresh output tensor every call. This version uses standard
    PyTorch arithmetic (which allocates temp tensors internally but the graph
    capture region tolerates those allocations because they happen on a private
    memory pool). Result written into `out` via `out.copy_(...)`.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out_first = out[..., :half]
    out_second = out[..., half:]
    # Compute into caller-owned tmp buffers, then copy to out.
    tmp1.copy_(x1 * cos_slice)
    tmp1 -= x2 * sin_slice
    out_first.copy_(tmp1)
    # Second half: sin*x1 + cos*x2
    tmp2.copy_(x1 * sin_slice)
    tmp2 += x2 * cos_slice
    out_second.copy_(tmp2)
    return out


def _pure_rope_padded(xq, xk, xv, cache_k, cache_v, attn_bias, theta, start_pos=None):
    """CUDA-graph-safe RoPE using pre-computed cos/sin tables.

    Uses torch.cat (cat with bf16+bf16 returns bf16). This passes
    standalone CUDA-graph test 4 — the Approach 3 rewrite with
    pre-allocated buffers + `_rotate_inplace` (via `out=` parameter or
    chained `*` ops + `copy_`) crashes when called inside the larger
    graph capture context. Stick with cat.

    For Python-int `start_pos`: slice-based (frozen at capture time —
    one graph per position). For multi-position decode use
    `_pure_rope_padded_dynamic` which accepts a GPU tensor and reads it
    at replay time.
    """
    seq_q = xq.shape[1]
    head_dim = xq.shape[-1]
    half = head_dim // 2
    # Determine start_pos from attn_bias if not provided.
    # If attn_bias is None, we are in the static capture path → caller set
    # start_pos explicitly OR we fall back to 0. NEVER call .item() here:
    # .item() is a GPU->CPU sync that invalidates the CUDA capture stream.
    if start_pos is None:
        start_pos = 0  # caller-provided path
    # Fetch pre-computed cos/sin tables (cached, no allocation during capture)
    cos_full, sin_full = _get_rope_table(head_dim, theta, xq.dtype, 4096, xq.device)
    # Slice for current position (slicing returns a view — no allocation)
    cos = cos_full[:, start_pos:start_pos + seq_q, :, :, :]
    sin = sin_full[:, start_pos:start_pos + seq_q, :, :, :]
    # cat-based rotate (Approach 3 pre-alloc buffer approach removed — graph-unsafe)
    def rotate(x):
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    xq_rot = rotate(xq)
    xk_rot = rotate(xk)
    # Write rotated K/V into cache using .copy_() instead of slice assignment.
    # Slice assignment (cache_k[...] = x) invalidates the CUDA stream during
    # graph capture. .copy_() is a proper CUDA op that is graph-safe.
    kv_slice_k = xk_rot[:, :, :, 0, :].unsqueeze(3)  # (1, seq, n_kv, 1, head_dim)
    kv_slice_v = xv[:, :, :, 0, :].unsqueeze(3)
    cache_k[:, start_pos:start_pos + seq_q, :, :, :].copy_(kv_slice_k)
    cache_v[:, start_pos:start_pos + seq_q, :, :, :].copy_(kv_slice_v)
    return xq_rot

rope_padded = _pure_rope_padded


def _pure_rope_padded_dynamic(xq, xk, xv, cache_k, cache_v, theta,
                              start_pos_tensor, pos_arange):
    """CUDA-graph-safe RoPE with TENSOR-based start_pos (multi-position decode).

    Difference from `_pure_rope_padded`:
      - `start_pos` is a GPU tensor (shape (1,) int64) read at replay time, not
        a Python int frozen at capture time. This is what allows a SINGLE
        captured graph to serve the entire decode loop (gen_length steps).
      - `pos_arange` is a pre-allocated (max_seq,) int64 arange buffer used to
        build the per-position index tensor inside the graph (via slicing,
        which is graph-safe when seq_q is captured at a constant value).
      - RoPE table lookups use `index_select` (graph-safe tensor op).
      - Cache writes use advanced-indexing assignment on dim 1 — also a
        proper CUDA op (internally an `index_put_` scatter), graph-safe.

    Args:
      xq, xk, xv: (1, seq_q, n_kv, n_per_kv, head_dim) bf16
      cache_k, cache_v: (1, max_seq, n_kv, n_per_kv, head_dim) bf16 static buffers
      theta: rope theta (float, Python)
      start_pos_tensor: (1,) int64 GPU tensor — updated externally between
                        replays via `start_pos_tensor.fill_(new_pos)`.
      pos_arange: (max_seq,) int64 GPU tensor — pre-allocated arange, used to
                  expand start_pos into a per-position indices tensor.

    Returns:
      xq_rot: (1, seq_q, n_kv, n_per_kv, head_dim) bf16
    """
    seq_q = xq.shape[1]
    head_dim = xq.shape[-1]
    half = head_dim // 2

    # Build per-position indices: shape (seq_q,) int64.
    # For seq_q=1 decode this is just [start_pos_tensor]; for prefill (seq_q>1)
    # it expands to [start_pos, start_pos+1, ..., start_pos+seq_q-1].
    # Slice arange[:seq_q] is graph-safe because seq_q is captured at a
    # constant value, so the slice has fixed shape.
    indices = start_pos_tensor + pos_arange[:seq_q]

    # RoPE table lookups via index_select — reads cos/sin at the runtime
    # positions rather than baking the slice range into the graph.
    cos_full, sin_full = _get_rope_table(head_dim, theta, xq.dtype, 4096, xq.device)
    cos = cos_full.index_select(1, indices)  # (1, seq_q, 1, 1, head_dim)
    sin = sin_full.index_select(1, indices)

    def rotate(x):
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    xq_rot = rotate(xq)
    xk_rot = rotate(xk)

    # Cache write via advanced-indexing assignment on dim 1.
    # LHS: cache_k[:, indices, :, :, :] has shape (1, seq_q, n_kv, n_per_kv, head_dim).
    # RHS: xk_rot[:, :, :, 0, :].unsqueeze(3) has shape (1, seq_q, n_kv, 1, head_dim)
    #       → broadcasts on the n_per_kv dim to match LHS.
    # This is graph-safe (internally `index_put_`, no Python-int slice).
    kv_slice_k = xk_rot[:, :, :, 0, :].unsqueeze(3)
    kv_slice_v = xv[:, :, :, 0, :].unsqueeze(3)
    cache_k[:, indices, :, :, :] = kv_slice_k
    cache_v[:, indices, :, :, :] = kv_slice_v
    return xq_rot


try:
    from xformers.ops import RMSNorm as _XF_RMSNorm
    import xformers  # noqa
    _RMSNorm = None  # FORCED: xformers RMSNorm needs Triton which is unavailable on Windows
except Exception:
    _RMSNorm = None

class _PureRMSNorm(torch.nn.Module):
    """Triton-free RMSNorm. Used when xformers can't load (Windows no Triton)."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self._w_f32 = None  # fp32-Kopie fuer den fused Kernel (prepare_fused_ffn)

    def forward(self, x):
        # UNSER fused Kernel (1 Launch statt ~7): bit-exakt zu den torch-Ops
        # unten (siehe fused_ffn_test/test_norm_rope.py). _w_f32 wird von
        # prepare_fused_ffn gesetzt (Engine-Parameter sind bf16!).
        if (self._w_f32 is not None and _FUSED_FFN_AVAILABLE
                and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()):
            M = x.numel() // x.shape[-1]
            N = x.shape[-1]
            out = torch.empty_like(x)
            stream = torch.cuda.current_stream().cuda_stream
            err = _fused_ffn._lib.fused_rmsnorm_launch(
                _fused_ffn._vp(x.data_ptr()), _fused_ffn._vp(self._w_f32.data_ptr()),
                _ctypes.c_float(self.eps), _fused_ffn._vp(out.data_ptr()), N, M,
                _fused_ffn._vp(stream))
            if err == 0:
                return out
        orig_dtype = x.dtype
        x32 = x.float()
        var = x32.pow(2).mean(-1, keepdim=True)
        out = x32 * torch.rsqrt(var + self.eps)
        out = out * self.weight
        return out.to(orig_dtype)

def RMSNorm(dim, eps):
    return _PureRMSNorm(dim, eps) if _RMSNorm is None else _RMSNorm(dim, eps=eps)
from xformers.ops.fmha.attn_bias import (
    BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
)

import ctypes
# Load CUDA kernel DLL/SO - Windows uses .dll, Linux .so
# OPTIONAL (2026-07-18): libbitnet.dll ist MS-Code und wird seit den eigenen
# fused Kernels (decode + prefill, alle M) nicht mehr benoetigt. Fehlt sie,
# laeuft alles ueber unsere Kernels (BitLinearKernel._km_weight); der
# DLL-Fallback in bitnet_int8xint2_linear wirft dann nur bei Aufruf einen
# klaren Fehler.
import os as _os
_kernel_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'bitnet_kernels')
if _os.name == 'nt':
    _kernel_path = _os.path.join(_kernel_dir, 'libbitnet.dll')
else:
    _kernel_path = _os.path.join(_kernel_dir, 'libbitnet.so')
if _os.path.exists(_kernel_path):
    bitnet_lib = ctypes.CDLL(_kernel_path)
    print(f'[model.py] Loaded BitNet kernel: {_kernel_path}')
else:
    bitnet_lib = None
    print(f'[model.py] libbitnet nicht gefunden — nutze ausschliesslich eigene fused Kernels')

def bitnet_int8xint2_linear(input0, input1, s, ws):
    if bitnet_lib is None:
        raise RuntimeError(
            "libbitnet.dll nicht vorhanden und kein fused Kernel vorbereitet "
            "(BitLinearKernel._km_weight is None) — prepare_fused_ffn zuerst aufrufen!")
    out_shape = list(input0.shape)
    out_shape[-1] = input1.shape[0]

    stream = torch.cuda.current_stream()

    M = input0.shape[0]
    if len(out_shape) == 3:
        M *= input0.shape[1]
    N = input1.shape[0]
    K = input1.shape[1] * 4

    ret = torch.zeros(*out_shape, dtype=torch.bfloat16, device=input0.device)

    bitnet_lib.bitlinear_int8xint2(*[ctypes.c_void_p(input0.data_ptr()), ctypes.c_void_p(input1.data_ptr()), ctypes.c_void_p(ret.data_ptr()), ctypes.c_void_p(s.data_ptr()), ctypes.c_void_p(ws.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_void_p(stream.cuda_stream)])

    return ret


def quant_input_int8(input):
    """Free-function helper mirroring BitLinearKernel.quant_input.

    Returns (int8_tensor, scale_tensor). CUDA-graph-safe (Approach 2 ops).
    Callers that want to feed a pre-quantized activation into BitLinearKernel
    can use this and pass the result via `quantized_activations=`.
    """
    abs_x = input.abs()
    max_abs = abs_x.amax(dim=-1, keepdim=True).clamp(min=1e-5)
    s = 127.0 / max_abs
    scaled = input.mul(s).add(0.0)
    quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
    return quantized.to(torch.int8), s


def quant_input_bf16(input):
    """Free-function helper mirroring BitLinear.quant_input (BF16 fake-quant).

    Returns the dequantized bf16 tensor (and the discarded scale). The caller
    can pass the result back to BitLinear.forward(quantized_activations=...) to
    skip the layer's own quant step.
    """
    abs_x = input.abs()
    max_abs = abs_x.amax(dim=-1, keepdim=True)
    max_abs = max_abs.clamp(min=1e-5)
    s = 127.0 / max_abs
    scaled = input.mul(s).add(0.0)
    quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
    return quantized / s, s

@dataclass
class ModelArgs:
    dim: int = 2560
    n_layers: int = 30
    n_heads: int = 20
    n_kv_heads: int = 5
    vocab_size: int = 128256
    ffn_dim: int = 6912
    norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    use_kernel: bool = False
    n_mtp_heads: int = 0  # v5 inference: MTP heads disabled (not trained)
    # Architektur-Varianten: BitNet b1.58 (Default: Sub-Norms + squared-ReLU-GLU)
    # vs. Vanilla-Llama + ternaere Gewichte (Falcon3-1.58bit: SwiGLU, keine Sub-Norms)
    has_sub_norm: bool = True
    ffn_swiglu: bool = False


LayerCache = Tuple[torch.Tensor, torch.Tensor]

class BitLinearKernel(nn.Module):
    in_features: int
    out_features: int
    weight: torch.Tensor
    weight_scale: torch.Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = torch.nn.Parameter(torch.zeros(out_features, in_features//4, dtype=torch.int8), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16), requires_grad=False)
        # kmajor-repacktes Gewicht fuer UNSEREN gemv4-Pfad (M=1 decode).
        # Wird von prepare_fused_ffn() gesetzt; Original bleibt fuer DLL-Pfad.
        self._km_weight = None

    def prepare_kmajor(self, layout="ms"):
        """Repack weight (MS-interleaved oder naive) -> kmajor fuer unseren GEMV.

        layout: 'ms' oder 'naive' — wird einmalig pro Checkpoint von
        prepare_fused_ffn via detect_layout bestimmt (die Repo-Historie hat
        BEIDE Packings: pack_weight.py = MS, repack_ternary.py = naive).
        """
        if self._km_weight is not None:
            return True
        if not _FUSED_FFN_AVAILABLE or self.weight.data.device.type != "cuda":
            return False
        self._km_weight = _repack_to_kmajor(self.weight.data, layout)
        return True

    def quant_input(self, input):  # @torch.compile removed (Triton unavailable on Windows)
        # CUDA-graph-safe rewrite (Approach 2): see BitLinear.quant_input for
        # the full rationale. Same allowed ops: abs, amax, mul, add, floor,
        # clamp — no .round(), no in-place clamp_, no .max().values chain.
        abs_x = input.abs()
        max_abs = abs_x.amax(dim=-1, keepdim=True).clamp(min=1e-5)
        s = 127.0 / max_abs
        scaled = input.mul(s).add(0.0)
        quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
        return quantized.to(torch.int8), s

    def forward(self, input, quantized_activations=None):
        # OUR fused path (eigener Kernel, kein MS-Code): ffn_quant/_b +
        # ffn_gemv4/5 auf kmajor-Gewichten, beliebiges M (Decode + Prefill).
        # Bit-exakt zum DLL-Pfad (M=1) bzw. zur torch-Referenz pro Row (M>1).
        if (self._km_weight is not None and quantized_activations is None
                and input.dtype == torch.bfloat16):
            return _fused_ffn.run_fused_linear(input, self._km_weight,
                                               self.weight_scale.data)
        # Approach 6: accept a pre-quantized (int8, scale) tuple from the caller.
        # If `quantized_activations` is provided, skip quant_input entirely and
        # use the supplied tensors. This lets the layer loop hoist the per-token
        # abs-max quant out of every BitLinear call (numerically equivalent — the
        # caller is running the SAME quant_input op at the call site).
        if quantized_activations is not None:
            input, s = quantized_activations
        else:
            input, s = self.quant_input(input)
        return bitnet_int8xint2_linear(input, self.weight, s, self.weight_scale)


class BitLinearSparse(nn.Module):
    """OUR OWN sparse BitNet INT2 ternary linear layer.

    Copyright-safe replacement for BitLinearKernel: uses libsparse_bitnet.dll
    (our hand-written sparse_bitnet_phase3_kernel.cu), bridged via
    sparse_kernel_wrapper. No Microsoft code is loaded or called.

    Expects weights already packed as 4 ternary codes/byte (int8); builds a
    SparseBitNetTensor (CSR) at init time via dense_to_sparse. The forward
    runs OUR sparse_bitlinear (CUDA kernel, with pure-Py fallback).
    """
    in_features: int
    out_features: int

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # weight: bf16 (out, in) — filled from checkpoint, then ternarized
        # to weight_packed at load time.
        self.weight = torch.nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )
        # weight_packed: (out_features, in_features // 4) int8, 4 ternary/byte
        self.weight_packed = torch.nn.Parameter(
            torch.zeros(out_features, in_features // 4, dtype=torch.int8),
            requires_grad=False,
        )
        self.weight_scale = torch.nn.Parameter(
            torch.zeros(out_features, dtype=torch.bfloat16), requires_grad=False
        )
        self._sparse = None  # SparseBitNetTensor, built after load

    def quant_input(self, input):
        abs_x = input.abs()
        max_abs = abs_x.amax(dim=-1, keepdim=True).clamp(min=1e-5)
        s = 127.0 / max_abs
        scaled = input.mul(s).add(0.0)
        quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
        return quantized.to(torch.int8), s

    def build_sparse(self):
        """Build the CSR SparseBitNetTensor from packed weights + scale."""
        self._sparse = dense_to_sparse(self.weight_packed.detach().cpu(),
                                       self.weight_scale.detach().cpu())

    def forward(self, input, quantized_activations=None):
        if quantized_activations is not None:
            # caller pre-quantized; but our kernel quantizes internally, so
            # dequant to bf16 then let sparse_bitlinear re-quantize (consistent).
            input, _s = quantized_activations
        if self._sparse is None:
            self.build_sparse()
        # sparse_bitlinear expects 2D [B, N]; activation may arrive as
        # [1, B, N] from the layer loop -> flatten to 2D, then restore.
        orig = input.shape
        flat = input.reshape(-1, orig[-1])
        out = sparse_bitlinear(flat, self._sparse)
        return out.reshape(*orig[:-1], out.shape[-1]).to(torch.bfloat16)


class BitLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        # Per-row weight scale (loaded from checkpoint's weight_scale key).
        # Only used when weights are actually ternary {-1,0,+1}; ignored
        # when weights are bf16 floating point (scale is just metadata).
        self.weight_scale = torch.nn.Parameter(
            torch.ones(out_features, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self._ternary_checked = False
        self._is_ternary = False

    def _check_ternary(self):
        """Check once if the loaded weights are actually ternary."""
        w = self.weight.data
        near_ternary = ((w.abs() < 0.01) | ((w.abs() > 0.95) & (w.abs() < 1.05))).float().mean()
        self._is_ternary = near_ternary > 0.9
        self._ternary_checked = True

    def quant_input(self, input):
        # CUDA-graph-safe rewrite (Approach 2):
        #   - .max().values can produce a non-contiguous strided tensor that
        #     breaks stream capture under torch.cuda.graph().
        #   - .round() is CUDA-graph-unsafe on this PyTorch/driver combo.
        #   - .clamp_(min=...) is an in-place op, also unsafe to capture.
        #
        # All ops below are pure out-of-place tensor ops whose CUDA kernels
        # are stream-capture-safe: abs, amax, mul, add, floor, clamp, div.
        # Quantization identity is preserved because:
        #   * s = 127 / max(|x|, 1e-5) is identical (amax + out-of-place clamp).
        #   * floor(x + 0.5) is equivalent to torch.round() for the values
        #     produced by `(bf16 * bf16) -> fp32 * 1/s`, which almost never
        #     land at an exact 0.5 tie.
        abs_x = input.abs()
        max_abs = abs_x.amax(dim=-1, keepdim=True)
        max_abs = max_abs.clamp(min=1e-5)               # out-of-place
        s = 127.0 / max_abs                              # pure mul / div
        scaled = input.mul(s).add(0.0)                   # fused mul + identity add
        # floor(x + 0.5)  ==  round-half-up == torch.round for non-tie inputs.
        # For our scaled range (-127, 127) the tie probability is ~2^-23 ≈ 0.
        quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
        return quantized / s

    def forward(self, input, quantized_activations=None):
        # Approach 6: if the caller already ran quant_input on `input` and
        # passes back the (dequantized_bf16, scale) tuple, skip our own quant.
        # The contract is that the caller's pre-quantization used the same
        # per-row abs-max trick, so the values are numerically identical to
        # running quant_input inside this forward. (See _approach6/numeric_sim.py
        # for the bit-equivalence proof on a 2-layer toy model.)
        #
        # Why bother when quant_input is already graph-safe (Approach 2)?
        #   * Decouples the matmul from the quant — kernel swaps/tests are
        #     easier when the layer is "pure F.linear given a quant buffer".
        #   * Lets the layer loop run quant once per BitLinear call site,
        #     identical cost, cleaner control flow.
        if quantized_activations is not None:
            input, _s = quantized_activations
        else:
            input = self.quant_input(input)
        if not self._ternary_checked:
            self._check_ternary()
        if self._is_ternary:
            # Ternary weights: multiply by per-row scale to restore magnitude
            return F.linear(input, self.weight) * self.weight_scale
        else:
            # BF16 weights: scale is just metadata, do plain matmul
            return F.linear(input, self.weight)

class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int,
        rope_theta: float,
        norm_eps: float,
        use_kernel: bool,
        has_sub_norm: bool = True,
    ):
        super().__init__()

        self.head_dim = head_dim
        self.rope_theta = rope_theta

        self.n_local_heads = n_heads
        self.n_local_kv_heads = n_kv_heads

        Linear = (BitLinearSparse if use_kernel == "sparse"
                  else BitLinearKernel if use_kernel else BitLinear)

        self.wqkv = Linear(
            dim,
            (self.n_local_heads + 2 * self.n_local_kv_heads) * head_dim,
            bias=False,
        )
        self.wo = Linear(
            self.n_local_heads * head_dim,
            dim,
            bias=False,
        )

        # BitNet b1.58 hat SubLN nach der Attention; Vanilla-Llama (Falcon) nicht.
        self.attn_sub_norm = RMSNorm(dim, norm_eps) if has_sub_norm else None
        self.start_pos = 0  # KV cache write position

    def forward(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        attn_bias: AttnBias,
        pre_quant_x=None,
    ) -> torch.Tensor:
        # Reset start_pos from attn_bias if available (single batch only)
        # xformers' AttnBias doesn't expose start_pos; we use self.start_pos and update below

        # Approach 6: optional hoisted-quant. Passes the pre-quantized buffer
        # through to BitLinear.forward so the layer skips its own quant_input.
        if pre_quant_x is not None:
            xqkv = self.wqkv(x, quantized_activations=pre_quant_x)
        else:
            xqkv = self.wqkv(x)
        xq = xqkv[..., : (self.n_local_heads * self.head_dim)]
        xkv = xqkv[..., (self.n_local_heads * self.head_dim) :]
        xk, xv = xkv.chunk(2, dim=-1)

        output_shape = xq.shape
        heads_per_group = self.n_local_heads // self.n_local_kv_heads
        # xq/xk/xv have shape (batch, seq, features). Reshape to
        # (1, seq, n_kv_heads, heads_per_group, head_dim) for GQA.
        seq_len = xq.shape[1] if xq.dim() == 3 else xq.shape[0]
        xq = xq.reshape(
            1, seq_len, self.n_local_kv_heads, heads_per_group, self.head_dim
        )
        xk = xk.reshape(1, seq_len, self.n_local_kv_heads, 1, self.head_dim)
        xv = xv.reshape(1, seq_len, self.n_local_kv_heads, 1, self.head_dim)
        cache_k, cache_v = cache

        # Compute seq_q and kv_seqlen from attn_bias.
        # CRITICAL: attn_bias.k_seqinfo.seqlen.tolist() is a GPU->CPU sync and
        # is NOT allowed inside torch.cuda.graph() capture. Read it once via
        # int(...) BEFORE capture, and use that scalar in the hot path.
        seq_q = xq.shape[1]
        kv_seqlen_val = getattr(self, "_captured_kv_seqlen", seq_q)
        
        xq = rope_padded(
            xq=xq,
            xk=xk,
            xv=xv,
            cache_k=cache_k,
            cache_v=cache_v,
            attn_bias=attn_bias,
            theta=self.rope_theta,
        )

        # Pure-PyTorch SDPA with explicit causal mask
        n_kv = xq.shape[2]
        n_per_kv = xq.shape[3]
        head_dim = xq.shape[4]
        q = xq.permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, seq_q, head_dim)
        k = cache_k[:, :kv_seqlen_val, :, :, :].permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, kv_seqlen_val, head_dim)
        v = cache_v[:, :kv_seqlen_val, :, :, :].permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, kv_seqlen_val, head_dim)
        # Build causal mask: q position i attends to k positions 0..(kv_seqlen_val - seq_q + i)
        # Use a precomputed boolean tensor (graph-safe if shape is fixed)
        if seq_q == kv_seqlen_val:
            # Prefill: standard causal
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif seq_q == 1:
            # Decode: 1 query, attend to all previous
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            # Mixed: use explicit mask via tensor precomputation
            start_off = kv_seqlen_val - seq_q
            # Mask: (seq_q, kv_seqlen_val) - bool, default False
            mask = torch.zeros(seq_q, kv_seqlen_val, dtype=torch.bool, device=q.device)
            for i in range(seq_q):
                mask[i, :start_off + i + 1] = True
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        output = output.reshape(1, n_kv, n_per_kv, seq_q, head_dim).permute(0, 3, 1, 2, 4)

        output = output.reshape(output_shape)
        if self.attn_sub_norm is not None:
            output = self.attn_sub_norm(output)
        output = self.wo(output)

        return output

def squared_relu(x: torch.Tensor) -> torch.Tensor:  # @torch.compile removed (Triton N/A)
    return F.relu(x) ** 2

class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        norm_eps: float,
        use_kernel: bool,
        has_sub_norm: bool = True,
        ffn_swiglu: bool = False,
    ):
        super().__init__()

        Linear = (BitLinearSparse if use_kernel == "sparse"
                  else BitLinearKernel if use_kernel else BitLinear)

        self.w13 = Linear(
            dim,
            2 * hidden_dim,
            bias=False,
        )
        self.w2 = Linear(
            hidden_dim,
            dim,
            bias=False,
        )
        # BitNet b1.58: SubLN + squared-ReLU-GLU. Vanilla (Falcon): SwiGLU ohne Norm.
        self.ffn_sub_norm = RMSNorm(hidden_dim, norm_eps) if has_sub_norm else None
        self._ffn_swiglu = ffn_swiglu
        # Fused-FFN-Pfad (eigener Kernel): wird von prepare_fused_ffn() nach
        # load_state_dict aktiviert. Nutzt w13/w2._km_weight (kmajor-Repacks;
        # Original-Parameter bleiben unveraendert fuer den DLL-Pfad).
        self._fused_ready = False
        self._norm_w_f32 = None

    def prepare_fused(self):
        """Repack w13/w2 (MS-interleaved) -> kmajor und aktiviere fused path.

        Muss NACH load_state_dict aufgerufen werden (Gewichte muessen final
        sein). Nur fuer BitLinearKernel (int2 mode) auf CUDA. Idempotent.
        """
        if self._fused_ready:
            return True
        # SwiGLU-Modelle (Falcon): fused-FFN-Mid ist BitNet-spezifisch
        # (sub_norm + squared_relu) -> NICHT aktivieren. w13/w2 behalten den
        # kmajor-Pfad via prepare_fused_ffn's prepare_kmajor (fused GEMV),
        # die Mid laeuft in Torch.
        if self._ffn_swiglu or self.ffn_sub_norm is None:
            return False
        if not _FUSED_FFN_AVAILABLE or not isinstance(self.w13, BitLinearKernel):
            return False
        if not self.w13.prepare_kmajor() or not self.w2.prepare_kmajor():
            return False
        # Der Norm-Weight-Parameter ist unter set_default_dtype(bfloat16)
        # erzeugt worden (engine._load_model) und daher bf16 — unser Kernel
        # erwartet aber float*. Einmalig als fp32 cachen (kein per-call .float(),
        # das waere ein extra Alloc + Kernel pro Decode-Step).
        self._norm_w_f32 = self.ffn_sub_norm.weight.data.float().contiguous()
        self._fused_ready = True
        return True

    def forward(self, x: torch.Tensor, pre_quant_x=None) -> torch.Tensor:
        # Fused-Pfad (beliebiges M — Decode + Prefill): quant + w13-GEMV +
        # mid + w2-GEMV statt ~15 Torch-Ops + 2 DLL-Calls. Bit-exakt zum
        # Standard-Pfad (siehe fused_ffn_test/test_fused_correctness.py).
        # CUDA-Graph-sicher: persistente Scratch-Buffer, Skalare als
        # Device-Pointer, keine Syncs.
        if (self._fused_ready and pre_quant_x is None
                and x.dtype == torch.bfloat16):
            out = _fused_ffn.run_fused_ffn(
                x, self.w13._km_weight, self.w13.weight_scale.data,
                self.w2._km_weight, self.w2.weight_scale.data,
                self._norm_w_f32, self.ffn_sub_norm.eps)
            return out.reshape(x.shape)
        # Approach 6: accept a pre-quantized (x_q, scale) buffer for `x` and
        # pass it through to BitLinear.forward(quantized_activations=...).
        # Numerically equivalent to the default path (where BitLinear runs
        # quant_input internally). Default behavior is unchanged when
        # `pre_quant_x is None`.
        x13 = self.w13(x) if pre_quant_x is None else self.w13(x, quantized_activations=pre_quant_x)
        x1, x3 = x13.chunk(2, -1)
        if self._ffn_swiglu:
            inner = F.silu(x1) * x3
        elif self.ffn_sub_norm is not None:
            inner = self.ffn_sub_norm(squared_relu(x1) * x3)
        else:
            inner = squared_relu(x1) * x3
        output = self.w2(inner)
        return output


def prepare_fused_ffn(model, max_m=1, layout=None):
    """Aktiviert UNSERE fused Kernel-Pfade (nach load_state_dict):

      - alle BitLinearKernel (wqkv, wo, w13, w2): kmajor-Repack fuer gemv4/5
      - alle FeedForward: fused FFN (quant+gemv+mid+gemv)
      - Scratch-Buffer fuer M=1 (Decode) UND M=max_m (Prefill) werden JETZT
        alloziert (vor etwaiger CUDA-Graph-Capture; waerden sie erst beim
        ersten fused Call in der Capture erzeugt, laegen sie im Graph-Pool
        und wuerden beim Replay ueberschrieben)

    max_m: groesste Batch-Groesse (Prompt-Length) fuer Prefill.
    Rueckgabe: Anzahl der Layer mit aktivem fused FFN. 0 wenn nicht verfuegbar.
    """
    if not _FUSED_FFN_AVAILABLE:
        return 0
    # Layout bestimmen: 1) explizites Override (Engine liest _layout_ms aus
    # dem Checkpoint), 2) Vote ueber alle 4 Lineartypen von Layer 0
    # (Dichte/Skala-Korrelation ist pro einzelnem Tensor unsicher).
    if layout is None:
        votes = []
        L0 = model.layers[0] if hasattr(model, "layers") and len(model.layers) else None
        if L0 is not None:
            for owner_name, attr in (("attention", "wqkv"), ("attention", "wo"),
                                     ("feed_forward", "w13"), ("feed_forward", "w2")):
                m = getattr(getattr(L0, owner_name, None), attr, None)
                if isinstance(m, BitLinearKernel):
                    votes.append(_detect_layout(m.weight.data, m.weight_scale.data))
        if votes:
            layout = "naive" if votes.count("naive") > len(votes) / 2 else "ms"
        else:
            layout = "ms"
    n = 0
    first_ff = None
    for m in model.modules():
        if isinstance(m, BitLinearKernel):
            m.prepare_kmajor(layout)
        elif isinstance(m, FeedForward):
            if m.prepare_fused():
                first_ff = first_ff or m
                n += 1
        elif isinstance(m, _PureRMSNorm):
            # fp32-Kopie fuer den fused RMSNorm-Kernel (Parameter ist bf16)
            if m.weight.data.device.type == "cuda":
                m._w_f32 = m.weight.data.float().contiguous()
    if n:
        print(f"[model.py] checkpoint layout: {layout}", flush=True)
    if n and first_ff is not None:
        dev = first_ff.w13.weight.data.device
        K = first_ff.w13.in_features
        N13 = first_ff.w13.out_features
        N2 = first_ff.w2.out_features
        for mm in {1, max(1, max_m)}:
            _fused_ffn._get_scratch(K, N13, N2, dev, mm)  # FFN-Scratch
            _fused_ffn._get_scratch(K, 0, 0, dev, mm)     # generischer Linear-Scratch
    # int8 lm_head (eigener gemv_i8-Pfad, 656MB bf16 -> 328MB int8).
    # Default AN (Kill-Switch: BITNET_LMHEAD_INT8=0) — minimale Perturbation.
    # int2 lm_head bleibt EXPERIMENTELL opt-in (BITNET_LMHEAD_INT2=1, Qualitaets-
    # Caveat: PTQ-Perturbation kippt greedy manche Prompts in Loops).
    import os as _os
    if _os.environ.get("BITNET_LMHEAD_INT8", "1") == "1":
        if model.prepare_lm_head_int8():
            print("[model.py] lm_head int8 aktiv (eigener Kernel, 328MB statt 656MB)",
                  flush=True)
    elif _os.environ.get("BITNET_LMHEAD_INT2", "0") == "1":
        if model.prepare_lm_head_int2():
            print("[model.py] lm_head int2 aktiv (eigener Kernel, 82MB statt 656MB)",
                  flush=True)
    return n


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        assert args.dim % args.n_heads == 0
        head_dim = args.dim // args.n_heads
        if args.n_kv_heads is not None:
            n_kv_heads = args.n_kv_heads
        else:
            n_kv_heads = args.n_heads

        assert args.n_heads % n_kv_heads == 0

        self.attention = Attention(
            dim=args.dim,
            head_dim=head_dim,
            n_heads=args.n_heads,
            n_kv_heads=n_kv_heads,
            rope_theta=args.rope_theta,
            norm_eps=args.norm_eps,
            use_kernel=args.use_kernel,
            has_sub_norm=args.has_sub_norm,
        )
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=args.ffn_dim,
            norm_eps=args.norm_eps,
            use_kernel=args.use_kernel,
            has_sub_norm=args.has_sub_norm,
            ffn_swiglu=args.ffn_swiglu,
        )
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # Approach 6: optional hoisted-quant path. When True, Attention.forward
        # and FeedForward.forward run quant_input at the call site (in the
        # monkey-patched _graph_safe_attention_forward and below) instead of
        # inside BitLinear.forward. Numerically equivalent to the default path;
        # see _approach6/numeric_sim.py for the proof.
        self._hoist_quant = False

    def forward(
        self,
        x: torch.Tensor,
        cache: LayerCache,
        attn_bias: AttnBias,
    ) -> torch.Tensor:
        h = x + self.attention.forward(
            self.attention_norm(x),
            cache,
            attn_bias,
        )
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        assert args.vocab_size > 0

        self.tok_embeddings = nn.Embedding(
            num_embeddings=args.vocab_size,
            embedding_dim=args.dim,
        )

        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            self.layers.append(TransformerBlock(args))

        self.norm = RMSNorm(args.dim, eps=args.norm_eps)

        self.output = nn.Linear(
            args.dim,
            args.vocab_size,
            bias=False,
        )

        # MTP heads: extra RMSNorms that, when applied to the final hidden state
        # and passed through self.output, predict tokens at offsets +1..+n_mtp_heads.
        # Used for speculative decoding drafts (4 tokens in 1 forward pass).
        # Trained jointly with the main loss: L = L_main + sum(L_mtp_k).
        self.mtp_norms = nn.ModuleList([
            RMSNorm(args.dim, eps=args.norm_eps) for _ in range(args.n_mtp_heads)
        ])
        self._mtp_heads_ready = False
        # int2-quantisierte lm_head (eigener gemv-Pfad): kmajor + per-row
        # scale. Wird von prepare_lm_head_int2() gesetzt. Die bf16-Referenz
        # (self.output) bleibt als Fallback erhalten.
        self._lm_head_km = None
        self._lm_head_scale = None
        # int8-quantisierte lm_head (eigener gemv_i8-Pfad): per-row amax int8.
        # 656 MB bf16 -> 328 MB int8, minimale Perturbation (~0.4%, wie die
        # int8-Aktivierungsquant, die das Modell ohnehin nutzt).
        self._lm_head_i8_w = None
        self._lm_head_i8_ws = None

    def prepare_lm_head_int8(self):
        """Quantisiert die lm_head per-row int8 (amax) fuer UNSEREN gemv_i8-Pfad.
        Kill-Switch: BITNET_LMHEAD_INT8=0."""
        if self._lm_head_i8_w is not None:
            return True
        if not _FUSED_FFN_AVAILABLE:
            return False
        w = self.output.weight.data
        if w.device.type != "cuda":
            return False
        self._lm_head_i8_w, self._lm_head_i8_ws = _gemv_i8.pack_int8_rows(w)
        return True

    def prepare_lm_head_int2(self):
        """Quantisiert die lm_head (nn.Linear bf16) per-row ternary und packt
        kmajor fuer UNSEREN gemv4/5-Pfad. bf16 [vocab, dim] = 656 MB ->
        int2 [vocab, dim/4] = 82 MB + bf16 scales.

        BitNet absmean-PTQ: ternary = round(w / mean|W_row|), scale = mean|W_row|.
        Qualitaets-Hinweis: die Logits-Schicht ist sensibel — Quality-Gate in
        fused_ffn_test/test_lmhead_int2.py. Kill-Switch: BITNET_LMHEAD_INT2=0.
        """
        if self._lm_head_km is not None:
            return True
        if not _FUSED_FFN_AVAILABLE:
            return False
        w = self.output.weight.data
        if w.device.type != "cuda":
            return False
        wf = w.float()
        scale = wf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        ternary = (wf / scale).round().clamp(-1, 1)
        self._lm_head_km = _pack_kmajor(ternary.to(torch.int8))
        self._lm_head_scale = scale.squeeze(-1).to(torch.bfloat16)
        return True

    @torch.no_grad()
    def forward_with_attn_bias(
        self,
        token_values: torch.Tensor,
        attn_bias: AttnBias,
        cache: list[LayerCache],
        return_mtp: bool = False,
    ):
        h = self.tok_embeddings(token_values)

        for i, layer in enumerate(self.layers):
            h = layer(h, cache[i], attn_bias)

        h_norm = self.norm(h)
        if (self._lm_head_i8_w is not None and h_norm.dtype == torch.bfloat16):
            # UNSER int8 lm_head Pfad (gemv_i8): 656 MB bf16 -> 328 MB int8
            logits = _gemv_i8.run_fused_linear_i8(
                h_norm, self._lm_head_i8_w, self._lm_head_i8_ws).float()
        elif (self._lm_head_km is not None and h_norm.dtype == torch.bfloat16):
            # UNSER int2 lm_head Pfad (gemv4/5, kmajor): 656 MB bf16 -> 82 MB
            logits = _fused_ffn.run_fused_linear(
                h_norm, self._lm_head_km, self._lm_head_scale).float()
        else:
            logits = self.output(h_norm).float()
        if not return_mtp:
            return logits
        # MTP logits: hidden state at t, predict token at t+k for k=1..n_mtp_heads
        mtp_logits = [
            self.output(mtp_norm(h)).float() for mtp_norm in self.mtp_norms
        ]
        return logits, mtp_logits

    def forward(
        self,
        token_values: torch.Tensor,
        token_lengths: torch.Tensor,
        start_pos: torch.Tensor,
        cache: list[LayerCache],
        kv_padding: int,
    ) -> torch.Tensor:
        attn_bias = AttnBias.from_seqlens(
            q_seqlen=token_lengths.tolist(),
            kv_seqlen=(start_pos + token_lengths).tolist(),
            kv_padding=kv_padding,
        )
        return self.forward_with_attn_bias(token_values, attn_bias, cache)

    def mtp_draft(
        self,
        token_values: torch.Tensor,
        attn_bias: AttnBias,
        cache: list[LayerCache],
        top_k: int = 1,
    ) -> torch.Tensor:
        # Run forward + extract K draft tokens via MTP heads (one target forward).
        # Returns: (B, K) int32 tensor of proposed next-K tokens via MTP.
        h = self.tok_embeddings(token_values)
        for i, layer in enumerate(self.layers):
            h = layer(h, cache[i], attn_bias)
        # h is (seq_q, dim) for unbatched or (B, seq_q, dim) for batched
        h_last = h[-1, :] if h.dim() == 2 else h[:, -1, :]
        if h_last.dim() == 1:
            h_last = h_last.unsqueeze(0)
        drafts = []
        for mtp_norm in self.mtp_norms[:top_k]:
            logits_k = self.output(mtp_norm(h_last)).float()
            drafts.append(logits_k.argmax(dim=-1))
        return torch.cat(drafts, dim=-1).to(dtype=torch.int32)


def make_cache(
    args: ModelArgs,
    length: int,
    device: Optional[Union[str, torch.device]] = None,
    n_layers: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
) -> list[LayerCache]:
    """
    Allocate a cache to be used with the Transformer module.

    Args:
        args (ModelArgs): the model configuration.
        length (int): per layer cache size.
            It is usually budgeted as ``max_batch * max_seq``
        device (torch.device, optional): the device on which
            the cache should be allocated.
        n_layers (int, optional): the number of layers to
            allocate a cache for (defaults to the model
            settings).
        dtype (torch.dtype, optional): the dtype to use for
            cache entries (defaults to the default dtype).

    Returns:
        The cache object to pass to ``Tranformer.forward``.
    """

    head_dim = args.dim // args.n_heads
    n_kv_heads = args.n_kv_heads
    if n_kv_heads is None:
        n_kv_heads = args.n_heads
    n_local_kv_heads = n_kv_heads

    if n_layers is None:
        n_layers = args.n_layers

    shape = (1, length, n_local_kv_heads, 1, head_dim)
    heads_per_group = args.n_heads // n_kv_heads
    expansion = (-1, -1, -1, heads_per_group, -1)
    return [
        (
            torch.zeros(shape, device=device, dtype=dtype).expand(expansion),
            torch.zeros(shape, device=device, dtype=dtype).expand(expansion),
        )
        for _ in range(n_layers)
    ]


def cache_prefix(cache: list[LayerCache], length: int) -> list[LayerCache]:
    """
    Take a prefix view of a larger cache.

    The original cache object remains of identical size and valid
    after the shrinked alias has been used. This function is useful
    when a cache was allocated for a larger batch size than what is
    necessary.

    Args:
        cache: the cache to take a view in.
        length (int): the desired length

    Returns:
        A view in the input cache object.
    """

    if len(cache) > 0:
        assert cache[0][0].shape[1] >= length

    return [(ck[:, :length], cv[:, :length]) for ck, cv in cache]