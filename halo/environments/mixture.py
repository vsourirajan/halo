"""Per-row environment routing: each row plays in the environment its ``route_field`` column names, under that
environment's own tools, turn cap and grader, while the trainer drives one environment."""

import random
from collections.abc import Callable, Mapping
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import EpisodePlayerMixin, PlayedEpisode, TurnRequest, play_episode

MIXTURE_ENVIRONMENT_KEY = "mixture_environment"


class MixtureEnvironment(EpisodePlayerMixin, EnvironmentBase):
    """``environments`` maps a route name to the environment serving the rows that carry it in ``route_field``. Every
    request of an episode carries only its own environment's tools, so a closed-book row is never offered another
    row's tools; the trainer trains each turn on the engine's own prompt ids."""

    rewrites_history_in_view = True

    def __init__(self, environments: Mapping[str, EnvironmentBase], route_field: str = "environment", **kwargs):
        super().__init__(**kwargs)
        if not environments:
            raise ValueError("MixtureEnvironment needs at least one environment.")
        if not isinstance(route_field, str) or not route_field:
            raise ValueError(f"MixtureEnvironment route_field must be a nonempty column name, got {route_field!r}")
        for name, env in environments.items():
            if env.TOOLS_ARRIVE_ON_RESET:
                raise ValueError(
                    f"mixture environment {name!r} learns its tools on reset; a mixture needs them up front."
                )
        self.environments = dict(environments)
        self.route_field = route_field
        self.requires_answer = any(env.requires_answer for env in self.environments.values())
        self.DRAWS_GROUP_CONTEXT = any(env.DRAWS_GROUP_CONTEXT for env in self.environments.values())

    def resolve_group_context(
        self, step: int, rng: random.Random, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """The draw of the environment the group's row routes to."""
        env = self.environments[self.route(context)]
        return env.resolve_group_context(step, rng, context) if env.DRAWS_GROUP_CONTEXT else {}

    def route(self, context: Mapping[str, Any] | None) -> str:
        name = (context or {}).get(self.route_field)
        if name not in self.environments:
            raise ValueError(
                f"row {self.route_field}={name!r} names no mixture environment; expected one of "
                f"{sorted(self.environments)}. Add {self.route_field!r} to context_fields."
            )
        return name

    def reject_settings_without_thinking(self) -> None:
        super().reject_settings_without_thinking()
        for env in self.environments.values():
            env.reject_settings_without_thinking()

    def build_scorers(self) -> None:
        super().build_scorers()
        for env in self.environments.values():
            env.build_scorers()

    def get_tools_schema(self) -> list[dict[str, Any]] | None:
        """Every tool any routed environment offers; each request carries only its own environment's."""
        seen: dict[str, dict[str, Any]] = {}
        for env in self.environments.values():
            for schema in env.get_tools_schema() or []:
                seen.setdefault(schema["function"]["name"], schema)
        return list(seen.values()) or None

    def observation_view(self, messages: list[Message]) -> list[Message]:
        raise ValueError(
            f"{type(self).__name__} trains each turn on the prompt ids its engine returned, and this turn carries none: "
            "serve with vLLM's --return-tokens-as-token-ids (or on SGLang) and train_on_sampled_tokens: true."
        )

    async def play(
        self,
        prompt: str | list[dict[str, Any]],
        context: dict[str, Any] | None,
        effort: EpisodeEffort,
        request_turn: TurnRequest,
        rollout: RolloutConfig,
        *,
        log_prefix: str,
        keep_lost: Callable[[Exception], bool],
    ) -> PlayedEpisode:
        name = self.route(context)
        env = self.environments[name]
        tools = env.get_tools_schema() or []

        async def request_own_tools(messages, config, turn_effort, **kwargs):
            kwargs.setdefault("tools", tools)
            return await request_turn(messages, config, turn_effort, **kwargs)

        played = await play_episode(
            env, prompt, context, effort, request_own_tools, rollout, log_prefix=log_prefix, keep_lost=keep_lost
        )
        info = played.trajectory.info
        info[MIXTURE_ENVIRONMENT_KEY] = name
        info[EPISODE_SLICES_KEY] = {**info.get(EPISODE_SLICES_KEY, {}), "environment": name}
        return played

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return self.environments[trajectory.info[MIXTURE_ENVIRONMENT_KEY]].rollout_metrics(trajectory)

    def close(self) -> None:
        for env in self.environments.values():
            env.close()
        super().close()

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        raise TypeError(f"{type(self).__name__} is graded by the environment each row routes to.")

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        raise TypeError(f"{type(self).__name__} plays whole episodes (play); it is never reset as one conversation.")

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        raise TypeError(f"{type(self).__name__} plays whole episodes (play); it is never stepped as one conversation.")
