"""The upstream Gemma 4 function the toolkit replaces at load: the text attention's rotary, on the bit-exact kernel of
``halo/kernels/rotary.py`` behind ``HALO_FUSED_ROTARY``. Any call the kernel does not serve (the vision tower's 2-D
rotary, fp32, a strided view) runs upstream's arithmetic."""

from __future__ import annotations

import functools

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.rotary import fused_rotary, supports_fused_rotary
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_ROTARY_ATTR = "_halo_fused_rotary"


def uses_fused_rotary() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_FUSED_ROTARY", True)


def _build_rotary(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
        if uses_fused_rotary() and supports_fused_rotary(x, cos, sin, unsqueeze_dim):
            return fused_rotary(x, cos, sin)
        return original(x, cos, sin, unsqueeze_dim)

    setattr(apply_rotary_pos_emb, _ROTARY_ATTR, True)
    return apply_rotary_pos_emb


def patch_gemma4_rotary() -> None:
    """Idempotent. A moved upstream signature raises."""
    original = gemma4_modeling.apply_rotary_pos_emb
    if getattr(original, _ROTARY_ATTR, False):
        return
    verify_upstream_parameters(original, ("x", "cos", "sin", "unsqueeze_dim"), "patch_gemma4_rotary")
    gemma4_modeling.apply_rotary_pos_emb = _build_rotary(original)


def rotary_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, int, int]]:
    """``(device, dtype, heads, head_dim)`` of every query and key the text attention layers of ``model`` rotate."""
    layouts = set()
    for module in model.modules():
        if not isinstance(module, gemma4_modeling.Gemma4TextAttention):
            continue
        weight = module.q_proj.weight
        for projection in (module.q_proj, module.k_proj):
            layouts.add((weight.device, weight.dtype, projection.out_features // module.head_dim, module.head_dim))
    return layouts


def warm_gemma4_rotary(model: nn.Module) -> None:
    """Compile the rotary kernels, forward and backward, for every layout of ``model`` the kernel serves, so no step
    compiles one. Rank-local, no collective."""
    if not uses_fused_rotary():
        return
    for device, dtype, heads, head_dim in sorted(rotary_layouts(model), key=str):
        x = torch.zeros(1, 1, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        cos = torch.zeros(1, 1, head_dim, device=device, dtype=dtype)
        if supports_fused_rotary(x, cos, cos, unsqueeze_dim=2):
            fused_rotary(x, cos, cos).sum().backward()


def apply_gemma4_patches() -> None:
    patch_gemma4_rotary()
    register_kernel_warmup(warm_gemma4_rotary)
