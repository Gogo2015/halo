"""Fused Triton kernels and low-memory head/LoRA primitives for Muse Glimmer.

Targets the dominant non-GEMM and memory bottlenecks measured on Muse-Glimmer-30B:
1. Chunked fused ``lm_head`` + ``output_multiplier`` + ``20 * tanh(x / 20)`` softcap + cross-entropy
   over only active (non-ignored) next-token positions, cutting peak logit VRAM by >50 GiB and
   skipping masked prompt tokens in the 202,048-vocab projection.
2. Single-pass Triton centered ``(1 + w)`` RMSNorm and fused residual-add + centered RMSNorm.
3. Single-kernel Triton weightless Q/K RMSNorm + ``qk_scale_factor`` + RoPE + head-transpose.
4. Fused Triton sigmoid output gate multiply ``attn_out * sigmoid(gate)``.
5. BF16 Tensor-Core LoRA linear with FP32 master adapter weights and fused ``addmm`` accumulation,
   eliminating FP32 activation copies and FP32 GEMMs on frozen base layers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Rows held at once when reducing centered-norm weight gradients (full fine-tune only; skipped under LoRA).
_WEIGHT_GRAD_ROWS = 4096
# Valid tokens projected per chunk in the fused Muse head (1024 * 202048 * 2B = ~414 MiB peak buffer).
_HEAD_CHUNK_TOKENS = 1024


# ---------------------------------------------------------------------------
# 1. Centered (1 + w) RMSNorm and fused residual-add + centered RMSNorm
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_fwd_single(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    offset = row * hidden + cols
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((x * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + offset, mask=mask, other=0.0)
        y = (res.to(tl.float32) + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offset, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_fwd_loop(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        acc += x * x
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = ((x * rstd) * (1.0 + w)).to(out_ptr.dtype.element_ty)
        if HAS_RESIDUAL:
            res = tl.load(res_ptr + base + cols, mask=mask, other=0.0)
            y = (res.to(tl.float32) + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_single(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    offset = row * hidden + cols
    dy = tl.load(dy_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dy_w = dy * (1.0 + w)
    coeff = (rstd * rstd * rstd) * (tl.sum(dy_w * x, axis=0) / hidden)
    dx = dy_w * rstd - x * coeff
    tl.store(dx_ptr + offset, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_loop(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < hidden
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dot += dy * (1.0 + w) * x
    coeff = (rstd * rstd * rstd) * (tl.sum(dot, axis=0) / hidden)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < hidden
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dx = dy * (1.0 + w) * rstd - x * coeff
        tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _norm_warps(block: int) -> int:
    if block >= 4096:
        return 8
    if block >= 1024:
        return 4
    return 2


def _centered_rmsnorm_dw(grad2d: torch.Tensor, x2d: torch.Tensor, rstd: torch.Tensor, weight_dtype: torch.dtype):
    hidden = x2d.shape[-1]
    dweight = torch.zeros(hidden, device=x2d.device, dtype=torch.float32)
    for start in range(0, x2d.shape[0], _WEIGHT_GRAD_ROWS):
        stop = start + _WEIGHT_GRAD_ROWS
        normed = x2d[start:stop].float() * rstd[start:stop, None]
        dweight += (grad2d[start:stop].float() * normed).sum(0)
    return dweight.to(weight_dtype)


class _CenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x2d = x.contiguous().view(-1, hidden)
        w = weight.contiguous()
        n_rows = x2d.shape[0]
        out = torch.empty_like(x2d)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        if hidden <= 8192:
            block = max(64, triton.next_power_of_2(hidden))
            _centered_rmsnorm_fwd_single[(n_rows,)](
                x2d, x2d, w, out, rstd, n_rows, hidden, eps, HAS_RESIDUAL=False, BLOCK=block, num_warps=_norm_warps(block)
            )
        else:
            _centered_rmsnorm_fwd_loop[(n_rows,)](
                x2d, x2d, w, out, rstd, n_rows, hidden, eps, HAS_RESIDUAL=False, BLOCK=1024, num_warps=4
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        hidden = x2d.shape[-1]
        n_rows = x2d.shape[0]
        dy2d = grad_out.contiguous().view(n_rows, hidden)
        dx2d = torch.empty_like(x2d)
        if hidden <= 8192:
            block = max(64, triton.next_power_of_2(hidden))
            _centered_rmsnorm_bwd_single[(n_rows,)](
                dy2d, x2d, w, rstd, dx2d, n_rows, hidden, BLOCK=block, num_warps=_norm_warps(block)
            )
        else:
            _centered_rmsnorm_bwd_loop[(n_rows,)](dy2d, x2d, w, rstd, dx2d, n_rows, hidden, BLOCK=1024, num_warps=4)
        dw = _centered_rmsnorm_dw(dy2d, x2d, rstd, w.dtype) if ctx.needs_input_grad[1] else None
        return dx2d.view(ctx.shape), dw, None


class _CenteredRMSNormResidualAddFn(torch.autograd.Function):
    """Fused ``residual + centered_rmsnorm(x, weight, eps)``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        hidden = shape[-1]
        x2d = x.contiguous().view(-1, hidden)
        res2d = residual.contiguous().view(-1, hidden)
        w = weight.contiguous()
        n_rows = x2d.shape[0]
        out = torch.empty_like(x2d)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        if hidden <= 8192:
            block = max(64, triton.next_power_of_2(hidden))
            _centered_rmsnorm_fwd_single[(n_rows,)](
                x2d, res2d, w, out, rstd, n_rows, hidden, eps, HAS_RESIDUAL=True, BLOCK=block, num_warps=_norm_warps(block)
            )
        else:
            _centered_rmsnorm_fwd_loop[(n_rows,)](
                x2d, res2d, w, out, rstd, n_rows, hidden, eps, HAS_RESIDUAL=True, BLOCK=1024, num_warps=4
            )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        hidden = x2d.shape[-1]
        n_rows = x2d.shape[0]
        dy2d = grad_out.contiguous().view(n_rows, hidden)
        dx2d = torch.empty_like(x2d)
        if hidden <= 8192:
            block = max(64, triton.next_power_of_2(hidden))
            _centered_rmsnorm_bwd_single[(n_rows,)](
                dy2d, x2d, w, rstd, dx2d, n_rows, hidden, BLOCK=block, num_warps=_norm_warps(block)
            )
        else:
            _centered_rmsnorm_bwd_loop[(n_rows,)](dy2d, x2d, w, rstd, dx2d, n_rows, hidden, BLOCK=1024, num_warps=4)
        dw = _centered_rmsnorm_dw(dy2d, x2d, rstd, w.dtype) if ctx.needs_input_grad[2] else None
        return dx2d.view(ctx.shape), grad_out, dw, None


def centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _CenteredRMSNormFn.apply(x, weight, eps)


def centered_rmsnorm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return _CenteredRMSNormResidualAddFn.apply(x, residual, weight, eps)


# ---------------------------------------------------------------------------
# 2. Fused Q/K weightless RMSNorm + scale + optional RoPE + [B, S, H, D] -> [B, H, S, D]
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["seq_len"])
def _qk_norm_rope_fwd_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    seq_len,
    n_heads,
    cos_batch_stride,
    eps,
    scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len

    cols = tl.arange(0, HALF_D)
    d = HALF_D * 2
    in_base = (bs * n_heads + h) * d
    x0 = tl.load(x_ptr + in_base + cols).to(tl.float32)
    x1 = tl.load(x_ptr + in_base + HALF_D + cols).to(tl.float32)

    rstd = tl.rsqrt((tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / d + eps)
    tl.store(rstd_ptr + bs * n_heads + h, rstd)

    n0 = x0 * (rstd * scale)
    n1 = x1 * (rstd * scale)

    if HAS_ROPE:
        cs_base = b * cos_batch_stride + s * d
        c0 = tl.load(cos_ptr + cs_base + cols).to(tl.float32)
        c1 = tl.load(cos_ptr + cs_base + HALF_D + cols).to(tl.float32)
        s0 = tl.load(sin_ptr + cs_base + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + HALF_D + cols).to(tl.float32)
        y0 = n0 * c0 - n1 * s0
        y1 = n1 * c1 + n0 * s1
    else:
        y0 = n0
        y1 = n1

    out_base = ((b * n_heads + h) * seq_len + s) * d
    tl.store(out_ptr + out_base + cols, y0.to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + out_base + HALF_D + cols, y1.to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["seq_len"])
def _qk_norm_rope_bwd_kernel(
    dy_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    seq_len,
    n_heads,
    cos_batch_stride,
    scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len

    cols = tl.arange(0, HALF_D)
    d = HALF_D * 2
    out_base = ((b * n_heads + h) * seq_len + s) * d
    dy0 = tl.load(dy_ptr + out_base + cols).to(tl.float32)
    dy1 = tl.load(dy_ptr + out_base + HALF_D + cols).to(tl.float32)

    if HAS_ROPE:
        cs_base = b * cos_batch_stride + s * d
        c0 = tl.load(cos_ptr + cs_base + cols).to(tl.float32)
        c1 = tl.load(cos_ptr + cs_base + HALF_D + cols).to(tl.float32)
        s0 = tl.load(sin_ptr + cs_base + cols).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + HALF_D + cols).to(tl.float32)
        dn0 = (dy0 * c0 + dy1 * s1) * scale
        dn1 = (dy1 * c1 - dy0 * s0) * scale
    else:
        dn0 = dy0 * scale
        dn1 = dy1 * scale

    in_base = (bs * n_heads + h) * d
    x0 = tl.load(x_ptr + in_base + cols).to(tl.float32)
    x1 = tl.load(x_ptr + in_base + HALF_D + cols).to(tl.float32)
    rstd = tl.load(rstd_ptr + bs * n_heads + h)

    dot = (tl.sum(dn0 * x0, axis=0) + tl.sum(dn1 * x1, axis=0)) / d
    coeff = rstd * rstd * rstd * dot
    dx0 = dn0 * rstd - x0 * coeff
    dx1 = dn1 * rstd - x1 * coeff

    tl.store(dx_ptr + in_base + cols, dx0.to(dx_ptr.dtype.element_ty))
    tl.store(dx_ptr + in_base + HALF_D + cols, dx1.to(dx_ptr.dtype.element_ty))


class _FusedQKNormRopeFn(torch.autograd.Function):
    """Fuses weightless RMSNorm + scale + optional RoPE + ``transpose(1, 2)`` for ``[B, S, H, D]``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        scale: float,
    ) -> torch.Tensor:
        b, s, h, d = x.shape
        x = x.contiguous()
        out = torch.empty((b, h, s, d), device=x.device, dtype=x.dtype)
        rstd = torch.empty((b * s, h), device=x.device, dtype=torch.float32)
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            cos_b_stride = cos_c.stride(0) if cos_c.shape[0] > 1 else 0
        else:
            cos_c = sin_c = x
            cos_b_stride = 0
        _qk_norm_rope_fwd_kernel[(b * s, h)](
            x,
            cos_c,
            sin_c,
            out,
            rstd,
            s,
            h,
            cos_b_stride,
            eps,
            scale,
            HAS_ROPE=has_rope,
            HALF_D=d // 2,
            num_warps=2,
        )
        ctx.save_for_backward(x, rstd, cos_c if has_rope else None, sin_c if has_rope else None)
        ctx.scale = scale
        ctx.has_rope = has_rope
        ctx.cos_b_stride = cos_b_stride
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, rstd, cos_c, sin_c = ctx.saved_tensors
        b, s, h, d = x.shape
        dy = grad_out.contiguous()
        dx = torch.empty_like(x)
        c_ptr = cos_c if ctx.has_rope else x
        s_ptr = sin_c if ctx.has_rope else x
        _qk_norm_rope_bwd_kernel[(b * s, h)](
            dy,
            x,
            c_ptr,
            s_ptr,
            rstd,
            dx,
            s,
            h,
            ctx.cos_b_stride,
            ctx.scale,
            HAS_ROPE=ctx.has_rope,
            HALF_D=d // 2,
            num_warps=2,
        )
        return dx, None, None, None, None


def fused_qk_norm_rope(
    x: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    scale: float = 1.0,
) -> torch.Tensor:
    return _FusedQKNormRopeFn.apply(x, cos, sin, eps, scale)


# ---------------------------------------------------------------------------
# 3. Fused sigmoid output gate: attn_out * sigmoid(gate)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g).to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + idx, (a * s).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(dy_ptr, a_ptr, g_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    da = dy * s
    dg = dy * a * s * (1.0 - s)
    tl.store(da_ptr + idx, da.to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + idx, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        a = attn_out.contiguous().view(gate.shape)
        g = gate.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n, 1024),)](a, g, out, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(a, g)
        ctx.attn_shape = attn_out.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a, g = ctx.saved_tensors
        dy = grad_out.contiguous()
        da = torch.empty_like(a)
        dg = torch.empty_like(g)
        n = g.numel()
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n, 1024),)](dy, a, g, da, dg, n, BLOCK=1024, num_warps=4)
        return da.view(ctx.attn_shape), dg


def fused_sigmoid_gate_mul(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _FusedSigmoidGateMulFn.apply(attn_out, gate)


# ---------------------------------------------------------------------------
# 4. Chunked fused Muse lm_head + output_multiplier + softcap + CE loss
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    n_rows,
    vocab_size,
    inv_denom,
    output_multiplier,
    scale,
    softcap,
    BLOCK_V: tl.constexpr,
):
    """One program per active token row: computes exact softcapped CE loss, greedy accuracy, and
    overwrites ``logits_ptr[row]`` in-place with ``dlogits`` so peak buffer stays O(chunk * V)."""
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row).to(tl.int64)
    base = row * vocab_size

    m_i = -float("inf")
    d_i = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros((), dtype=tl.int64)
    target_s = 0.0

    for start in range(0, vocab_size, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(logits_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        s = softcap * tanh(raw * scale)
        s_masked = tl.where(mask, s, -float("inf"))

        block_max = tl.max(s_masked, axis=0)
        new_m = tl.maximum(m_i, block_max)
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(s_masked - new_m), 0.0), axis=0)
        m_i = new_m

        better = block_max > best_val
        best_val = tl.where(better, block_max, best_val)
        best_idx = tl.where(better, start + tl.argmax(s_masked, axis=0).to(tl.int64), best_idx)

        is_tgt = mask & (cols.to(tl.int64) == target)
        target_s += tl.sum(tl.where(is_tgt, s, 0.0), axis=0)

    lse = m_i + tl.log(d_i)
    tl.store(losses_ptr + row, (lse - target_s) * inv_denom)
    tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    # Pass 2: fused softcap + CE gradient written back in-place.
    for start in range(0, vocab_size, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(logits_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tanh(raw * scale)
        s = softcap * u
        p = tl.exp(s - lse)
        ds = tl.where(cols.to(tl.int64) == target, p - 1.0, p) * inv_denom
        dx = ds * output_multiplier * (1.0 - u * u)
        tl.store(logits_ptr + base + cols, dx.to(logits_ptr.dtype.element_ty), mask=mask)


class _FusedMuseHeadCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        output_multiplier: float,
        softcap: float,
        num_items_in_batch: torch.Tensor | int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, h = hidden_states.shape
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, h)
        shift_labels = labels[:, 1:].reshape(-1)

        valid_mask = shift_labels != LABEL_IGNORE_INDEX
        valid_idx = valid_mask.nonzero(as_tuple=True)[0]
        n_valid = int(valid_idx.numel())

        if n_valid == 0:
            zero = hidden_states.sum() * 0.0
            ctx.empty = True
            ctx.input_shape = hidden_states.shape
            ctx.has_bias = bias is not None
            ctx.weight_needs_grad = weight.requires_grad
            ctx.bias_needs_grad = bias is not None and bias.requires_grad
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.device = hidden_states.device
            return zero, torch.zeros((), device=hidden_states.device, dtype=torch.float32)

        if num_items_in_batch is not None:
            denom = float(num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch)
            inv_denom = 1.0 / denom if denom > 0.0 else 0.0
        else:
            inv_denom = 1.0 / float(n_valid)

        active_hidden = shift_hidden.index_select(0, valid_idx).contiguous()
        active_targets = shift_labels.index_select(0, valid_idx).contiguous()

        vocab_size = weight.shape[0]
        scale = float(output_multiplier) / float(softcap)
        dh_active = torch.empty_like(active_hidden)
        dw = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if weight.requires_grad else None
        db = (
            torch.zeros(bias.shape, device=bias.device, dtype=torch.float32)
            if (bias is not None and bias.requires_grad)
            else None
        )

        total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
        total_correct = torch.zeros((), device=hidden_states.device, dtype=torch.int64)

        w_cast = weight if weight.dtype == active_hidden.dtype else weight.to(active_hidden.dtype)
        b_cast = None if bias is None else (bias if bias.dtype == active_hidden.dtype else bias.to(active_hidden.dtype))

        for start in range(0, n_valid, _HEAD_CHUNK_TOKENS):
            end = min(start + _HEAD_CHUNK_TOKENS, n_valid)
            h_chunk = active_hidden[start:end]
            t_chunk = active_targets[start:end]
            c_rows = end - start

            logits_chunk = F.linear(h_chunk, w_cast, b_cast)
            losses_chunk = torch.empty(c_rows, device=hidden_states.device, dtype=torch.float32)
            correct_chunk = torch.empty(c_rows, device=hidden_states.device, dtype=torch.int32)

            _softcap_ce_inplace_kernel[(c_rows,)](
                logits_chunk,
                t_chunk,
                losses_chunk,
                correct_chunk,
                c_rows,
                vocab_size,
                inv_denom,
                float(output_multiplier),
                scale,
                float(softcap),
                BLOCK_V=4096,
                num_warps=8,
            )

            total_loss += losses_chunk.sum()
            total_correct += correct_chunk.sum(dtype=torch.int64)

            # logits_chunk now holds dlogits in-place.
            dh_active[start:end] = logits_chunk @ w_cast
            if dw is not None:
                dw.add_(logits_chunk.t() @ h_chunk)
            if db is not None:
                db.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

        token_accuracy = total_correct.float() / float(n_valid)
        ctx.empty = False
        ctx.input_shape = hidden_states.shape
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(
            dh_active,
            valid_idx,
            dw.to(weight.dtype) if dw is not None else None,
            db.to(bias.dtype) if db is not None else None,
        )
        return total_loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        if ctx.empty:
            dh = torch.zeros(ctx.input_shape, device=ctx.device, dtype=ctx.weight_dtype)
            dw = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=ctx.weight_dtype) if ctx.weight_needs_grad else None
            db = (
                torch.zeros(ctx.weight_shape[0], device=ctx.device, dtype=ctx.weight_dtype)
                if ctx.bias_needs_grad
                else None
            )
            return dh, dw, db, None, None, None, None

        dh_active, valid_idx, dw, db = ctx.saved_tensors
        b, s, h = ctx.input_shape
        scaled_dh = dh_active * grad_loss.to(dh_active.dtype)
        dh_shift = torch.zeros((b * (s - 1), h), device=dh_active.device, dtype=dh_active.dtype)
        dh_shift.index_copy_(0, valid_idx, scaled_dh)
        dh = torch.zeros((b, s, h), device=dh_active.device, dtype=dh_active.dtype)
        dh[:, :-1, :] = dh_shift.view(b, s - 1, h)
        if dw is not None:
            dw = dw * grad_loss.to(dw.dtype)
        if db is not None:
            db = db * grad_loss.to(db.dtype)
        return dh, dw, db, None, None, None, None


def fused_muse_head_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    *,
    output_multiplier: float,
    softcap: float,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedMuseHeadCrossEntropyFn.apply(
        hidden_states, weight, bias, labels, output_multiplier, softcap, num_items_in_batch
    )


# ---------------------------------------------------------------------------
# 5. BF16 Tensor-Core LoRA linear with FP32 master weights & fused addmm
# ---------------------------------------------------------------------------


class _FastBF16LoraLinearFn(torch.autograd.Function):
    """Runs base + LoRA in ``x``'s low-precision dtype while keeping FP32 master adapter weights/grads."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        a_cast: torch.Tensor,
        b_cast: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])

        base_out = F.linear(x2d, base_w, base_b)
        h = F.linear(x2d, a_cast)
        base_out.addmm_(h, b_cast.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x2d, h, base_w, a_cast, b_cast)
        ctx.scaling = scaling
        ctx.shape = shape
        ctx.has_bias = base_b is not None
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        return base_out.view(*shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, h, base_w, a_cast, b_cast = ctx.saved_tensors
        dy2d = grad_out.reshape(-1, base_w.shape[0])
        scaling = ctx.scaling

        d_b = (dy2d.t() @ h).to(ctx.lora_b_dtype) * scaling if ctx.needs_input_grad[4] else None
        d_h = dy2d @ b_cast
        d_h.mul_(scaling)
        d_a = (d_h.t() @ x2d).to(ctx.lora_a_dtype) if ctx.needs_input_grad[3] else None

        dx = None
        if ctx.needs_input_grad[0]:
            dx2d = dy2d @ base_w
            dx2d.addmm_(d_h, a_cast)
            dx = dx2d.view(ctx.shape)

        d_base_w = (dy2d.t() @ x2d).to(base_w.dtype) if ctx.needs_input_grad[1] else None
        d_base_b = dy2d.sum(dim=0).to(base_w.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return dx, d_base_w, d_base_b, d_a, d_b, None, None, None


def fast_bf16_lora_linear(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
    *,
    a_cast: torch.Tensor | None = None,
    b_cast: torch.Tensor | None = None,
) -> torch.Tensor:
    if a_cast is None:
        a_cast = lora_a_w.detach().to(x.dtype)
    if b_cast is None:
        b_cast = lora_b_w.detach().to(x.dtype)
    return _FastBF16LoraLinearFn.apply(x, base_w, base_b, lora_a_w, lora_b_w, a_cast, b_cast, scaling)
