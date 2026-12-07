#!/usr/bin/env python
"""Gemma 4's rotary on the fused kernel equals upstream's ``apply_rotary_pos_emb`` bit for bit, output and input
gradient, at the sliding and global geometries; fp32 and the knob off run upstream's arithmetic."""

import os

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.models.families.gemma4 import patch_gemma4_rotary
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 11
# (batch, positions, heads, head_dim): Gemma 4 26B-A4B's sliding query and key, its global query and key, and a head
# count that is not a power of two.
GEOMETRIES = ((2, 1000, 16, 256), (2, 1000, 8, 256), (1, 4096, 16, 512), (1, 4096, 2, 512), (1, 77, 3, 128))


def _tables(batch: int, positions: int, head_dim: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's construction: ``cat(freqs, freqs)`` over integer positions, with the zero frequencies of a partial
    rotary in the second quarter."""
    inv_freq = 1.0 / (10_000 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    inv_freq[head_dim // 8 :] = 0.0
    position_ids = torch.arange(positions, device=device, dtype=torch.float32).expand(batch, positions)
    freqs = position_ids[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate(rotary, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, grad: torch.Tensor):
    leaf = x.clone().requires_grad_(True)
    out = rotary(leaf * 1, cos, sin, unsqueeze_dim=2)
    out.backward(grad)
    return out.detach(), leaf.grad


def _check_bitwise(device, dtype: torch.dtype) -> None:
    patched = gemma4_modeling.apply_rotary_pos_emb
    eager = patched.__wrapped__
    for batch, positions, heads, head_dim in GEOMETRIES:
        x = torch.randn(batch, positions, heads, head_dim, device=device, dtype=dtype) * 3
        grad = torch.randn_like(x)
        cos, sin = _tables(batch, positions, head_dim, device, dtype)
        expected, expected_grad = _rotate(eager, x, cos, sin, grad)
        out, x_grad = _rotate(patched, x, cos, sin, grad)
        mismatched = int((out != expected).sum()), int((x_grad != expected_grad).sum())
        log(f"  {dtype} {(batch, positions, heads, head_dim)}: mismatched out {mismatched[0]}, grad {mismatched[1]}")
        assert mismatched == (0, 0), f"{dtype} {(batch, positions, heads, head_dim)}: {mismatched} elements differ"


def _check_kernel_engages(device) -> None:
    """The fused path keeps only the tables: no MulBackward from upstream's eager graph."""
    x = torch.randn(1, 8, 2, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos, sin = _tables(1, 8, 64, device, torch.bfloat16)
    out = gemma4_modeling.apply_rotary_pos_emb(x * 1, cos, sin, unsqueeze_dim=2)
    assert type(out.grad_fn).__name__ == "_RotaryBackward", f"bf16 call took {type(out.grad_fn).__name__}"
    os.environ["HALO_FUSED_ROTARY"] = "0"
    try:
        off = gemma4_modeling.apply_rotary_pos_emb(x * 1, cos, sin, unsqueeze_dim=2)
    finally:
        del os.environ["HALO_FUSED_ROTARY"]
    assert type(off.grad_fn).__name__ == "AddBackward0", f"knob off took {type(off.grad_fn).__name__}"
    fp32 = gemma4_modeling.apply_rotary_pos_emb(x.float(), cos.float(), sin.float(), unsqueeze_dim=2)
    assert type(fp32.grad_fn).__name__ == "AddBackward0", f"fp32 call took {type(fp32.grad_fn).__name__}"


@gpu_test_main(min_world_size=1, prefix="test_gemma4_fused_rotary")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    torch.manual_seed(SEED)
    patch_gemma4_rotary()
    patch_gemma4_rotary()
    for dtype in (torch.bfloat16, torch.float16):
        log(f"\n--- {dtype} against upstream's rotary ---")
        name = f"bitwise_{str(dtype).removeprefix('torch.')}"
        record_check(checks, name, lambda dtype=dtype: _check_bitwise(ctx.device, dtype))
    log("\n--- dispatch ---")
    record_check(checks, "kernel_engages_and_falls_back", lambda: _check_kernel_engages(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
