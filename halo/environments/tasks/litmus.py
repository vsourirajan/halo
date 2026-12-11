"""Litmus molecular-property QA (NVIDIA Nemotron-RL-litmus-bench) as a closed-book environment graded by
:mod:`halo.environments.tasks.litmus_grader` against the row's own answer contract."""

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.litmus_grader import litmus_reward, resolve_contract
from halo.environments.tools.definitions import NativeToolRegistry

# The row fields the dataset's context_fields carry into an episode; ``match`` travels as a JSON string.
CONTRACT_FIELDS = ("answer_type", "answer_format", "output_regex", "match", "use_box_format", "property_type")


class LitmusEnvironment(NativeToolUseEnvironment):
    """Closed-book: the prompt carries its own answer-format instruction, so no system prompt is added."""

    DEFAULT_MAX_TURNS = 1
    requires_answer = True

    def __init__(
        self,
        float_rel_tol: float = 1e-6,
        float_abs_tol: float = 1e-6,
        tool_registry: NativeToolRegistry | None = None,
        **kwargs,
    ):
        """``tool_registry`` is a subclass's hook for tools beside the closed-book contract; none by default."""
        self.float_rel_tol, self.float_abs_tol = float(float_rel_tol), float(float_abs_tol)
        super().__init__(tool_registry=tool_registry or NativeToolRegistry(), **kwargs)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Raises at episode start on a row whose contract the grader cannot resolve."""
        traj = super()._reset_single(prompt, context)
        context = context or {}
        contract = {field: context.get(field) for field in CONTRACT_FIELDS}
        if isinstance(contract["match"], str):
            contract["match"] = json.loads(contract["match"]) if contract["match"] else None
        resolve_contract(contract)
        traj.info["expected_answer"] = context.get(ANSWER_KEY)
        traj.info["litmus_contract"] = contract
        return traj

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return trajectory.info.get("expected_answer")

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        expected = trajectory.info.get("expected_answer")
        if expected is None:
            return super()._grade_episode(trajectory, context)
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        return EpisodeGrade(
            litmus_reward(
                trajectory.info.get("final_response", ""),
                expected,
                trajectory.info["litmus_contract"],
                float_rel_tol=self.float_rel_tol,
                float_abs_tol=self.float_abs_tol,
            )
        )
