"""Prioritized level replay (PLR) over a dataset's tasks for GRPO: TRL's ``RepeatSampler`` layout with each round's
tasks drawn when the iteration reaches them, unseen tasks first, then by the rank of a task's score mixed with its
staleness, leaving out the tasks of the rounds still in flight. Scores are the EMA of a task's mean absolute
within-group advantage, fed back by the trainer; every rank holds the same state, so every rank draws alike."""

import dataclasses
import random
from collections import deque
from collections.abc import Iterator, Mapping
from typing import Any

from torch.utils.data import Sampler

from halo.config_validation import require_finite, require_int


@dataclasses.dataclass(frozen=True)
class TaskReplaySettings:
    """``score_ema`` weighs a task's newest score, ``temperature`` sharpens the rank prioritization
    (``rank ** (-1 / temperature)``), ``staleness`` mixes in how many rounds ago a task was last drawn, and
    ``inflight_rounds`` is how many of the latest rounds are still unscored, whose tasks are not drawn again."""

    score_ema: float = 0.8
    temperature: float = 1.0
    staleness: float = 0.05
    inflight_rounds: int = 2

    def __post_init__(self) -> None:
        owner = type(self).__name__
        require_finite(owner, gt=0, le=1, score_ema=self.score_ema)
        require_finite(owner, gt=0, temperature=self.temperature)
        require_finite(owner, ge=0, le=1, staleness=self.staleness)
        require_int(owner, ge=0, inflight_rounds=self.inflight_rounds)


class TaskReplaySampler(Sampler[int]):
    """Yields what ``RepeatSampler(num_tasks, mini_repeat_count, batch_size, repeat_count)`` does per round, a round's
    ``batch_size`` distinct tasks, each ``mini_repeat_count`` times, the whole round ``repeat_count`` times; one
    iteration is ``num_tasks // batch_size`` rounds. :meth:`update` takes a round's scores once its advantages exist.
    """

    def __init__(
        self,
        num_tasks: int,
        *,
        mini_repeat_count: int,
        batch_size: int,
        repeat_count: int,
        seed: int,
        settings: TaskReplaySettings,
    ):
        owner = type(self).__name__
        require_int(owner, ge=1, mini_repeat_count=mini_repeat_count, batch_size=batch_size, repeat_count=repeat_count)
        if num_tasks < batch_size:
            raise ValueError(f"{owner}: {num_tasks} tasks cannot fill a round of {batch_size} distinct tasks")
        self.num_tasks = num_tasks
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.settings = settings
        self._rng = random.Random(seed)
        self._scores: dict[int, float] = {}
        self._last_drawn: dict[int, int] = {}
        self._rounds = 0
        self._inflight: deque[tuple[int, ...]] = deque(maxlen=settings.inflight_rounds)

    def __len__(self) -> int:
        return (self.num_tasks // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count

    def __iter__(self) -> Iterator[int]:
        for _ in range(self.num_tasks // self.batch_size):
            tasks = self.draw_round()
            for _ in range(self.repeat_count):
                for task in tasks:
                    yield from (task,) * self.mini_repeat_count

    def draw_round(self) -> tuple[int, ...]:
        """The next round's tasks: never-drawn tasks first, uniformly, the rest by replay priority."""
        held = {task for tasks in self._inflight for task in tasks}
        unseen = [task for task in range(self.num_tasks) if task not in self._last_drawn and task not in held]
        drawn = self._rng.sample(unseen, min(len(unseen), self.batch_size))
        if len(drawn) < self.batch_size:
            candidates = [task for task in self._last_drawn if task not in held]
            if len(candidates) < self.batch_size - len(drawn):
                raise ValueError(
                    f"{type(self).__name__}: {len(candidates)} tasks are free to replay but the round needs "
                    f"{self.batch_size - len(drawn)} more, as {len(held)} are still in flight: lower inflight_rounds "
                    f"or the round's size, or add tasks."
                )
            drawn += self._weighted_sample(candidates, self.batch_size - len(drawn))
        for task in drawn:
            self._last_drawn[task] = self._rounds
        self._rounds += 1
        self._inflight.append(tuple(drawn))
        return tuple(drawn)

    def update(self, scores: Mapping[int, float]) -> None:
        """A round's mean absolute within-group advantage per task, blended into each task's score."""
        weight = self.settings.score_ema
        for task, score in scores.items():
            require_finite(type(self).__name__, ge=0, **{f"score of task {task}": score})
            old = self._scores.get(task)
            self._scores[task] = float(score) if old is None else weight * float(score) + (1 - weight) * old

    def replay_weights(self, candidates: list[int]) -> list[float]:
        """``(1 - staleness) * rank-priority + staleness * staleness-priority`` over ``candidates``, each part
        normalized. A task drawn but never scored ranks as score 0, and tasks of one score share their mean rank, so
        no task index is preferred. Every candidate was drawn in an earlier round, so each age is at least 1."""
        rank = _mean_ranks({task: self._scores.get(task, 0.0) for task in candidates})
        by_rank = [rank[task] ** (-1.0 / self.settings.temperature) for task in candidates]
        ages = [self._rounds - self._last_drawn[task] for task in candidates]
        rho = self.settings.staleness
        rank_total, age_total = sum(by_rank), sum(ages)
        return [(1 - rho) * p / rank_total + rho * age / age_total for p, age in zip(by_rank, ages, strict=True)]

    def _weighted_sample(self, candidates: list[int], count: int) -> list[int]:
        """``count`` distinct tasks, each pick weighted by :meth:`replay_weights` over the tasks left."""
        left, picked = list(candidates), []
        for _ in range(count):
            task = self._rng.choices(left, self.replay_weights(left))[0]
            left.remove(task)
            picked.append(task)
        return picked

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_tasks": self.num_tasks,
            "rng": self._rng.getstate(),
            "scores": dict(self._scores),
            "last_drawn": dict(self._last_drawn),
            "rounds": self._rounds,
            "inflight": [list(tasks) for tasks in self._inflight],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Refuses a state saved over another dataset's tasks."""
        if state["num_tasks"] != self.num_tasks:
            raise ValueError(
                f"{type(self).__name__}: the saved task replay covers {state['num_tasks']} tasks, this dataset "
                f"{self.num_tasks}: a resumed run must train on the dataset it saved."
            )
        self._rng.setstate(state["rng"])
        self._scores = {int(task): float(score) for task, score in state["scores"].items()}
        self._last_drawn = {int(task): int(drawn) for task, drawn in state["last_drawn"].items()}
        self._rounds = int(state["rounds"])
        self._inflight.clear()
        self._inflight.extend(tuple(tasks) for tasks in state["inflight"])


def _mean_ranks(scores: Mapping[int, float]) -> dict[int, float]:
    """1 for the highest score; tied tasks take the mean of the ranks they span."""
    order = sorted(scores, key=lambda task: -scores[task])
    ranks: dict[int, float] = {}
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[start]]:
            end += 1
        for task in order[start : end + 1]:
            ranks[task] = (start + end) / 2 + 1
        start = end + 1
    return ranks
