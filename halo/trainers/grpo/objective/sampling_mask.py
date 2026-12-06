"""Sampler-cut replay: the set a top-k/top-p cut kept at each sampled token, read off the engine's processed
candidates, over which every trainer scoring pass renormalizes the policy."""

from typing import NamedTuple

import torch

from halo.environments.episodes.candidate_logprobs import NO_CANDIDATE_ID

SUPPORT_IDS_KEY = "rollout_support_ids"
"""Batch key of the kept set: int32 ``[rows, completion_width, K]``, the candidate ids with a finite processed log-prob,
unused slots -1."""

# The kept set's sampler mass is 1 up to float32 rounding of K processed log-probs; past this the engine's candidates
# are not the renormalized cut.
SAMPLER_MASS_TOLERANCE = 1e-2


class SupportStats(NamedTuple):
    """Counts over the positions of ``mask`` that carry a kept set: ``positions``, the summed kept-set size and sampler
    mass, how many sampled tokens fall outside it, and how many positions' sampler mass misses 1."""

    positions: torch.Tensor
    kept: torch.Tensor
    sampler_mass: torch.Tensor
    sampled_outside: torch.Tensor
    mass_off: torch.Tensor


def support_ids(topk_ids: torch.Tensor, topk_logps: torch.Tensor) -> torch.Tensor:
    """The candidates the cut kept: a processed log-prob of ``-inf`` is a token the cut removed."""
    return torch.where(torch.isfinite(topk_logps), topk_ids, NO_CANDIDATE_ID).to(topk_ids.dtype)


def support_stats(
    support: torch.Tensor, topk_logps: torch.Tensor, completion_ids: torch.Tensor, mask: torch.Tensor
) -> SupportStats:
    """Device-side sums over ``mask`` ``[rows, T]``; ``completion_ids`` are the sampled tokens."""
    kept = support >= 0
    at = mask.bool() & kept.any(dim=-1)
    mass = torch.where(kept, topk_logps.exp(), 0.0).sum(dim=-1)
    inside = (support == completion_ids.unsqueeze(-1).to(support.dtype)).any(dim=-1)
    return SupportStats(
        positions=at.sum(),
        kept=(kept.sum(dim=-1) * at).sum(),
        sampler_mass=torch.where(at, mass, 0.0).sum(),
        sampled_outside=(at & ~inside).sum(),
        mass_off=(at & ((mass - 1.0).abs() > SAMPLER_MASS_TOLERANCE)).sum(),
    )
