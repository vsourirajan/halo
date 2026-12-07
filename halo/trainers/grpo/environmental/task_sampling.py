"""PLR task sampling (``task_sampling: plr``) for the environmental GRPO trainer: the train split's tasks numbered in a
``task_index`` column, the round sampler replaced by a :class:`TaskReplaySampler` of the same geometry, each training
round's mean absolute advantage per task merged across ranks into it, and its state saved beside a checkpoint."""

import logging
import os
from collections.abc import Sequence
from functools import partial

import torch
from torch.utils.data import IterableDataset
from trl.trainer.utils import RepeatSampler

from halo.checkpoint.atomic import atomic_torch_save
from halo.checkpoint.format import TASK_REPLAY_FILE
from halo.checkpoint.parallel.reading import consensus_read
from halo.data.task_replay import TaskReplaySampler
from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.runtime.collectives import combine_across_ranks
from halo.runtime.consensus import DeferredRankFailure
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

TASK_INDEX_KEY = "task_index"


def merge_task_scores(payloads: Sequence[dict[int, tuple[float, int]]]) -> dict[int, float]:
    """Every rank's ``(sum, count)`` of absolute advantages per task as one mean per task. A TP group's ranks report
    the leader's same rows, which leave each mean as it is."""
    totals: dict[int, list[float]] = {}
    for payload in payloads:
        for task, (total, count) in payload.items():
            entry = totals.setdefault(task, [0.0, 0])
            entry[0] += total
            entry[1] += count
    return {task: total / count for task, (total, count) in sorted(totals.items()) if count}


def task_of(result: RolloutResult) -> int | None:
    """The ``task_index`` a rollout's trajectory carries in its context, ``None`` for a rollout that lost it."""
    context = result.trajectory.info.get(CONTEXT_KEY) if result.trajectory is not None else None
    return None if not context or context.get(TASK_INDEX_KEY) is None else int(context[TASK_INDEX_KEY])


def round_task_scores(
    rollout_results: Sequence[RolloutResult], advantages: torch.Tensor, valid: torch.Tensor, num_generations: int
) -> dict[int, tuple[float, int]]:
    """This rank's ``(sum, count)`` of each group's valid members' absolute advantages, by the group's task. A group
    with no valid member or no task index reports nothing."""
    magnitudes = advantages[: len(rollout_results)].abs().tolist()
    kept = valid[: len(rollout_results)].tolist()
    scores: dict[int, tuple[float, int]] = {}
    for start in range(0, len(rollout_results), num_generations):
        members = range(start, start + num_generations)
        task = next((task for task in (task_of(rollout_results[i]) for i in members) if task is not None), None)
        counted = [magnitudes[i] for i in members if kept[i]]
        if task is None or not counted:
            continue
        total, count = scores.get(task, (0.0, 0))
        scores[task] = (total + sum(counted), count + len(counted))
    return scores


class TaskReplayMixin:
    """Mixed in ahead of ``GenerationRoundMixin`` (whose round sampler it replaces) and ``AsyncRolloutMixin`` (whose
    sidecar hooks it extends). The host calls :meth:`_configure_task_replay` once its train split is set and
    :meth:`_feed_task_replay` with each training round's advantages."""

    _task_replay: TaskReplaySampler | None = None
    # A resumed state read before the sampler was built, applied when it is.
    _task_replay_resumed: dict | None = None

    def _configure_task_replay(self) -> None:
        """Number the train split's tasks and keep HF's resume from skipping batches: a skipped batch would draw rounds
        that never train, and the restored sampler already starts past the trained ones."""
        if self.async_config.task_replay_settings() is None:
            return
        dataset = self.train_dataset
        if self._dataset_presharded or isinstance(dataset, IterableDataset) or not hasattr(dataset, "add_column"):
            raise ValueError(
                "task_sampling: plr draws from one indexed dataset every rank numbers alike, and this train split is "
                f"{'pre-sharded per data-parallel rank' if self._dataset_presharded else 'not an indexed Dataset'}. "
                "Train from one Hub or local dataset, or set task_sampling: uniform."
            )
        if TASK_INDEX_KEY in dataset.column_names:
            raise ValueError(
                f"task_sampling: plr numbers the tasks in a {TASK_INDEX_KEY!r} column, which this dataset already has. "
                "Rename that column."
            )
        self.train_dataset = dataset.add_column(TASK_INDEX_KEY, list(range(len(dataset))))
        self.args.ignore_data_skip = True
        if is_global_main_process():
            logger.info(
                f"PLR task sampling over {len(dataset)} tasks: {self.async_config.task_replay_settings()}; "
                "ignore_data_skip set, since the sampler's saved state carries a resume."
            )

    def _get_train_sampler(self, dataset=None):
        """The round sampler the base builds, replaced under PLR by one of its geometry. A second call returns the
        sampler the first built, which holds the run's scores and any resumed state."""
        sampler = super()._get_train_sampler(dataset)
        settings = self.async_config.task_replay_settings()
        if settings is None:
            return sampler
        if not isinstance(sampler, RepeatSampler):
            raise TypeError(
                f"task_sampling: plr replaces TRL's RepeatSampler, but the train sampler is a {type(sampler).__name__}: "
                "the installed TRL moved its round sampler. Set task_sampling: uniform."
            )
        if self._task_replay is not None:
            return self._task_replay
        self._task_replay = TaskReplaySampler(
            len(sampler.data_source),
            mini_repeat_count=sampler.mini_repeat_count,
            batch_size=sampler.batch_size,
            repeat_count=sampler.repeat_count,
            seed=self.args.seed,
            settings=settings,
        )
        if self._task_replay_resumed is not None:
            self._task_replay.load_state_dict(self._task_replay_resumed)
            self._task_replay_resumed = None
        return self._task_replay

    def _feed_task_replay(
        self,
        rollout_results: Sequence[RolloutResult],
        advantages: torch.Tensor,
        valid: torch.Tensor,
        num_generations: int,
    ) -> None:
        """COLLECTIVE under PLR, once per training round on every rank: the round's per-task scores merged over the
        world into every rank's sampler, so every rank's next draw is the same."""
        if self._task_replay is None:
            return
        scores = round_task_scores(rollout_results, advantages, valid, num_generations)
        self._task_replay.update(combine_across_ranks(scores, merge_task_scores, what="PLR task scores"))

    def _persist_trainer_sidecars(self, checkpoint_dir: str) -> None:
        """Every rank holds the same sampler state, so the main process writes it; a failed write raises on every
        rank."""
        super()._persist_trainer_sidecars(checkpoint_dir)
        if self._task_replay is None:
            return
        guard = DeferredRankFailure(f"PLR task replay write to {checkpoint_dir}")
        if is_global_main_process():
            state = self._task_replay.state_dict()
            guard.run(partial(atomic_torch_save, os.path.join(checkpoint_dir, TASK_REPLAY_FILE), lambda: state))
        guard.reject()

    def _restore_trainer_sidecars(self, checkpoint: str) -> None:
        """A PLR run resumed from a checkpoint without the sampler's state would replay its tasks as if never drawn,
        so that refuses."""
        super()._restore_trainer_sidecars(checkpoint)
        if self.async_config.task_replay_settings() is None:
            return
        state, path = consensus_read(
            os.path.join(checkpoint, TASK_REPLAY_FILE),
            partial(torch.load, map_location="cpu", weights_only=True),
            what="PLR task replay state",
            checkpoint=checkpoint,
        )
        if path is None:
            raise ValueError(
                f"task_sampling: plr resumes from {checkpoint}, which holds no {TASK_REPLAY_FILE}: it was saved under "
                "task_sampling: uniform. Resume with task_sampling: uniform, or start a fresh run."
            )
        if self._task_replay is not None:
            self._task_replay.load_state_dict(state)
        else:
            self._task_replay_resumed = state
