"""A Triton kernel for the single-tensor ``x * cos + rotate_half(x) * sin`` rotary, forward and backward, rounding where
the eager bf16 ops round so it matches them bit for bit. One program per position rotates every head of it; the head
count and width are compile-time, the position count is the grid."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rotary_cells(HEADS: tl.constexpr, HALF: tl.constexpr, HEADS_PAD: tl.constexpr, HALF_PAD: tl.constexpr):
    position = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, HEADS_PAD)
    cols = tl.arange(0, HALF_PAD)
    in_cell = (heads[:, None] < HEADS) & (cols[None, :] < HALF)
    cells = position * HEADS * 2 * HALF + heads[:, None] * 2 * HALF + cols[None, :]
    table = position * 2 * HALF + cols
    return cells, in_cell, table, cols < HALF


@triton.jit
def _round(value, dtype):
    return value.to(dtype).to(tl.float32)


@triton.jit
def _rotary_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    HEADS: tl.constexpr, HALF: tl.constexpr, HEADS_PAD: tl.constexpr, HALF_PAD: tl.constexpr,
):  # fmt: skip
    cells, in_cell, table, in_table = _rotary_cells(HEADS, HALF, HEADS_PAD, HALF_PAD)
    dtype = out_ptr.dtype.element_ty
    x1 = tl.load(x_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + cells + HALF, mask=in_cell, other=0.0).to(tl.float32)
    cos1 = tl.load(cos_ptr + table, mask=in_table, other=0.0).to(tl.float32)[None, :]
    cos2 = tl.load(cos_ptr + table + HALF, mask=in_table, other=0.0).to(tl.float32)[None, :]
    sin1 = tl.load(sin_ptr + table, mask=in_table, other=0.0).to(tl.float32)[None, :]
    sin2 = tl.load(sin_ptr + table + HALF, mask=in_table, other=0.0).to(tl.float32)[None, :]
    # rotate_half(x) is cat(-x2, x1); each product and the sum round to the input dtype, as the eager ops do.
    out1 = _round(x1 * cos1, dtype) + _round(-x2 * sin1, dtype)
    out2 = _round(x2 * cos2, dtype) + _round(x1 * sin2, dtype)
    tl.store(out_ptr + cells, out1.to(dtype), mask=in_cell)
    tl.store(out_ptr + cells + HALF, out2.to(dtype), mask=in_cell)


@triton.jit
def _rotary_bwd_kernel(
    grad_ptr, cos_ptr, sin_ptr, dx_ptr,
    HEADS: tl.constexpr, HALF: tl.constexpr, HEADS_PAD: tl.constexpr, HALF_PAD: tl.constexpr,
):  # fmt: skip
    cells, in_cell, table, in_table = _rotary_cells(HEADS, HALF, HEADS_PAD, HALF_PAD)
    dtype = dx_ptr.dtype.element_ty
    g1 = tl.load(grad_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    g2 = tl.load(grad_ptr + cells + HALF, mask=in_cell, other=0.0).to(tl.float32)
    cos1 = tl.load(cos_ptr + table, mask=in_table, other=0.0).to(tl.float32)[None, :]
    cos2 = tl.load(cos_ptr + table + HALF, mask=in_table, other=0.0).to(tl.float32)[None, :]
    sin1 = tl.load(sin_ptr + table, mask=in_table, other=0.0).to(tl.float32)[None, :]
    sin2 = tl.load(sin_ptr + table + HALF, mask=in_table, other=0.0).to(tl.float32)[None, :]
    # Autograd's form: the cos product's gradient plus the rotated half's, each rounded, summed once.
    dx1 = _round(g1 * cos1, dtype) + _round(g2 * sin2, dtype)
    dx2 = _round(g2 * cos2, dtype) - _round(g1 * sin1, dtype)
    tl.store(dx_ptr + cells, dx1.to(dtype), mask=in_cell)
    tl.store(dx_ptr + cells + HALF, dx2.to(dtype), mask=in_cell)


def _launch(kernel, source: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    batch, seq, heads, width = source.shape
    out = torch.empty_like(source)
    half = width // 2
    # Without it the compiler contracts a product and the sum into one FMA, dropping the product's rounding.
    kernel[(batch * seq,)](
        source, cos, sin, out,
        HEADS=heads, HALF=half, HEADS_PAD=triton.next_power_of_2(heads), HALF_PAD=triton.next_power_of_2(half),
        enable_fp_fusion=False,
    )  # fmt: skip
    return out


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        return _launch(_rotary_fwd_kernel, x, cos, sin)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _launch(_rotary_bwd_kernel, grad_out.contiguous(), cos, sin), None, None


def supports_fused_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    """Whether :func:`fused_rotary` computes this call: a contiguous ``[B, S, H, D]`` bf16 or fp16 CUDA ``x`` with even
    ``D``, rotated by contiguous ``[B, S, D]`` tables of its dtype that carry no gradient, unsqueezed at the head dim."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and unsqueeze_dim == 2
        and x.dim() == 4
        and x.shape[-1] % 2 == 0
        and x.is_contiguous()
        and cos.dtype == sin.dtype == x.dtype
        and cos.shape == sin.shape == (x.shape[0], x.shape[1], x.shape[3])
        and cos.is_contiguous()
        and sin.is_contiguous()
        and not (cos.requires_grad or sin.requires_grad)
    )


def fused_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x * cos[:, :, None] + rotate_half(x) * sin[:, :, None]`` for a call :func:`supports_fused_rotary` accepts.
    The graph keeps only the tables."""
    return _Rotary.apply(x, cos, sin)
