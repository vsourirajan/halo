"""Linear length penalty shaping (Reflection AI Beam style): linearly penalizes episode completion tokens past a
target threshold up to a saturation ceiling, optionally gated to correct episodes so incorrect attempts are never
nudged toward premature empty answers."""

from collections.abc import Mapping
from typing import Any

from halo.config_validation import present, require_bool, require_finite, require_int
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory

LENGTH_PENALTY_COMPONENT = "length_penalty"
_ORGANIZATION_INFO_KEY = "organization"
_ORG_TOKEN_METRIC_KEYS = ("critical_path_tokens", "output_tokens")


def episode_completion_tokens(trajectory: Trajectory) -> int:
    """Total completion tokens attributable to one episode.

    For ``OrganizationEnvironment`` trajectories, reads ``critical_path_tokens`` (falling back to ``output_tokens``)
    from ``trajectory.info["organization"]["metrics"]`` so parallel specialist swarms are rewarded for shorter
    critical paths rather than penalized for parallel fan-out.

    For single-agent trajectories, sums ``len(message.token_ids)`` across assistant turns when engine token IDs are
    present, falling back to ``reasoning_tokens`` plus a 4-chars/token estimate of visible text (or 4-chars/token of
    visible text + thinking) when running without engine token IDs.
    """
    org_record = trajectory.info.get(_ORGANIZATION_INFO_KEY)
    if isinstance(org_record, Mapping):
        org_metrics = org_record.get("metrics")
        if isinstance(org_metrics, Mapping):
            for key in _ORG_TOKEN_METRIC_KEYS:
                value = org_metrics.get(key)
                if not isinstance(value, bool) and isinstance(value, int | float) and value >= 0:
                    return int(round(value))

    total = 0
    for message in trajectory.messages:
        if message.role != "assistant":
            continue
        if message.token_ids is not None:
            total += len(message.token_ids)
        elif message.reasoning_tokens is not None:
            total += message.reasoning_tokens + (len(message.content) // 4)
        else:
            total += (len(message.content) + len(message.thinking or "")) // 4
    return total


class LinearLengthPenaltyMixin:
    """Optional episode-level linear length penalty in ``[-weight, 0]`` recorded as ``reward/length_penalty``.

    Formula::

        excess = clip((tokens - target_tokens) / (max_tokens - target_tokens), 0.0, 1.0)
        penalty = -weight * excess

    Disabled (no ``reward/length_penalty`` key emitted) when ``length_penalty_weight == 0.0``. When enabled and
    ``length_penalty_correct_only`` is true (default), episodes whose objective falls below
    ``length_penalty_min_objective`` receive ``0.0`` penalty so the policy never learns to abort hard problems early.
    """

    SHAPING_COMPONENTS: tuple[str, ...] = (LENGTH_PENALTY_COMPONENT,)

    def _init_length_penalty(
        self,
        length_penalty_weight: float = 0.0,
        length_penalty_target_tokens: int = 0,
        length_penalty_max_tokens: int | None = None,
        length_penalty_correct_only: bool = True,
        length_penalty_min_objective: float = 0.5,
    ) -> None:
        owner = type(self).__name__
        require_finite(
            owner,
            ge=0,
            why=" (a magnitude: the sign is applied where it is charged)",
            length_penalty_weight=length_penalty_weight,
        )
        require_int(owner, ge=0, length_penalty_target_tokens=length_penalty_target_tokens)
        require_int(owner, ge=1, **present(length_penalty_max_tokens=length_penalty_max_tokens))
        require_bool(owner, length_penalty_correct_only=length_penalty_correct_only)
        require_finite(owner, ge=0, le=1, length_penalty_min_objective=length_penalty_min_objective)

        if length_penalty_weight > 0 and length_penalty_max_tokens is None:
            raise ValueError(
                f"{owner}: length_penalty_max_tokens must be set when length_penalty_weight > 0 "
                f"(got length_penalty_weight={length_penalty_weight!r})"
            )
        if length_penalty_max_tokens is not None and length_penalty_max_tokens <= length_penalty_target_tokens:
            raise ValueError(
                f"{owner}: length_penalty_max_tokens ({length_penalty_max_tokens}) must be strictly greater than "
                f"length_penalty_target_tokens ({length_penalty_target_tokens})"
            )

        self.length_penalty_weight = float(length_penalty_weight)
        self.length_penalty_target_tokens = length_penalty_target_tokens
        self.length_penalty_max_tokens = length_penalty_max_tokens
        self.length_penalty_correct_only = length_penalty_correct_only
        self.length_penalty_min_objective = float(length_penalty_min_objective)

    def compute_length_penalty(self, trajectory: Trajectory, objective: float) -> float | None:
        """Compute the episode's linear length penalty in ``[-weight, 0]``, or ``None`` when disabled."""
        if self.length_penalty_weight == 0.0:
            return None
        if self.length_penalty_correct_only and objective < self.length_penalty_min_objective:
            return 0.0
        assert self.length_penalty_max_tokens is not None
        tokens = episode_completion_tokens(trajectory)
        span = self.length_penalty_max_tokens - self.length_penalty_target_tokens
        excess = min(max((tokens - self.length_penalty_target_tokens) / span, 0.0), 1.0)
        return -self.length_penalty_weight * excess

    def _grade_shaping(self, trajectory: Trajectory, grade: EpisodeGrade) -> dict[str, float]:
        shaping = dict(super()._grade_shaping(trajectory, grade))  # type: ignore[misc]
        penalty = self.compute_length_penalty(trajectory, grade.objective)
        if penalty is not None:
            shaping[LENGTH_PENALTY_COMPONENT] = penalty
        return shaping
