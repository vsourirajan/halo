"""Sampler Replay tensor primitives (arXiv:2611.41862): bit-exact STE replacement, Activation Trust Weighting
(ATW) cosine-distance weights, and clipped k3 KL regularization toward the sampler."""

from dataclasses import dataclass

import torch

# Int64 [rows] indexing the round's ragged RolloutSamplerReplay table (-1: unrecorded / filler row), riding the batch
# dict row-aligned so TRL's shuffle, length ordering and packed bins move replay entries with their rows.
SAMPLER_REPLAY_ROWS_KEY = "sampler_replay_rows"

ATW_METRIC_PREFIX = "atw"
SAMPLER_REPLAY_METRIC_PREFIX = "sampler_replay"
SAMPLER_KL_LOG_RATIO_CLIP = 20.0
SAMPLER_KL_MAX = 10.0


@dataclass(frozen=True)
class AtwResult:
    """Per-token Activation Trust Weighting tensors aligned to ``[B, completion_width]``."""

    weight: torch.Tensor
    distance: torch.Tensor
    worst_layer: torch.Tensor


def ste_replace(
    trainer_tensor: torch.Tensor,
    positions: torch.Tensor,
    recorded: torch.Tensor,
    *,
    batch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Straight-Through Estimator overwrite: returns a clone whose indexed entries equal ``recorded`` bit-for-bit in
    forward while propagating the identity gradient to ``trainer_tensor`` in backward."""
    out = trainer_tensor.clone()
    with torch.no_grad():
        values = recorded.to(dtype=out.dtype)
        if out.ndim == 3:
            if batch_indices is None:
                out[0, positions] = values
            else:
                out[batch_indices, positions] = values
        else:
            out[positions] = values
    return out


def atw_weights_from_cosine(
    lowest_cosine: torch.Tensor, threshold: float, active_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weight, distance)`` with ``distance = max(0, 1 - lowest_cosine)`` and ``weight = max(0, 1 - distance / tau)``.
    Raises if any active position carries a non-finite distance (missing recorded layer or NaN hidden state)."""
    distance = 1.0 - lowest_cosine.float()
    if active_mask is not None:
        if not torch.isfinite(distance[active_mask]).all():
            raise RuntimeError(
                "ATW encountered a non-finite layer cosine distance on a trained token: a sampling position had no "
                "recorded layer state or produced NaN/Inf activations."
            )
        distance = torch.where(active_mask, distance, 0.0)
    elif not torch.isfinite(distance).all():
        raise RuntimeError(
            "ATW encountered a non-finite layer cosine distance: a position had no recorded layer state or NaN."
        )
    distance = distance.clamp_min(0.0)
    weight = (1.0 - distance / threshold).clamp_min(0.0)
    if active_mask is not None:
        weight = torch.where(active_mask, weight, 1.0)
    return weight, distance


def atw_surrogate_logps(logps: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Surrogate log-probs whose value is ``logps`` (preserving TRL's ratio and DAPO denominator) and whose gradient
    is ``weights.detach() * grad(logps)``."""
    detached = logps.detach()
    return detached + weights.detach().to(logps.dtype) * (logps - detached)


def sampler_kl_k3(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Clipped k3 estimator of ``KL(q || p)``: ``min(exp(log_r) - log_r - 1, 10)`` with ``log_r = clip(log_p - log_q,
    -20, 20)``. Non-negative; gradient w.r.t. ``log_p`` is ``p/q - 1`` inside the bounds."""
    log_r = (log_p - log_q.detach().to(log_p.dtype)).clamp(-SAMPLER_KL_LOG_RATIO_CLIP, SAMPLER_KL_LOG_RATIO_CLIP)
    return (log_r.exp() - log_r - 1.0).clamp_max(SAMPLER_KL_MAX)
