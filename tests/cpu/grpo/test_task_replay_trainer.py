"""The trainer's PLR seams: the round sampler swapped for a TaskReplaySampler of its geometry, the train split's tasks
numbered, each training round's mean absolute advantage per task merged and fed to the sampler, the sampler's state saved
beside a checkpoint and restored on resume, and the plr_* knobs' defaults and refusals."""

import types

import pytest
import torch
from datasets import Dataset
from trl.trainer.utils import RepeatSampler

from halo.checkpoint.format import RESUME_SIDECAR_FILES, TASK_REPLAY_FILE
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.task_replay import TaskReplaySampler
from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.trainers.grpo.environmental.task_sampling import (
    TASK_INDEX_KEY,
    TaskReplayMixin,
    merge_task_scores,
    round_task_scores,
)

_TWO_SERVERS = [{"url": "http://engine-a:8000"}, {"url": "http://engine-b:8000"}]


class _Base:
    """What sits under the mixin in the trainer: TRL's round sampler and the sidecar hooks' chain."""

    def _get_train_sampler(self, dataset=None):
        return RepeatSampler(list(range(12)), mini_repeat_count=2, batch_size=3, repeat_count=4, seed=0)

    def _persist_trainer_sidecars(self, checkpoint_dir):
        self.persisted = checkpoint_dir

    def _restore_trainer_sidecars(self, checkpoint):
        self.restored = checkpoint


class _Host(TaskReplayMixin, _Base):
    def __init__(self, **config):
        self.async_config = AsyncRolloutConfig(**config)
        self.args = types.SimpleNamespace(seed=0, ignore_data_skip=False)
        self._dataset_presharded = False
        self.train_dataset = Dataset.from_dict({"prompt": [f"task {i}" for i in range(12)], "answer": ["1"] * 12})


def _rollout(task: int | None):
    context = {} if task is None else {TASK_INDEX_KEY: task}
    return types.SimpleNamespace(trajectory=types.SimpleNamespace(info={CONTEXT_KEY: context}))


def test_ranks_scores_merge_into_one_mean_per_task_and_tp_copies_change_none():
    merged = merge_task_scores([{3: (2.0, 4)}, {3: (1.0, 2), 5: (0.5, 1)}])
    assert merged == {3: 0.5, 5: 0.5}
    assert merge_task_scores([{3: (2.0, 4)}, {3: (2.0, 4)}]) == {3: 0.5}, "a TP sibling reports the leader's rows"


def test_a_round_scores_each_groups_valid_members_by_its_task():
    results = [_rollout(7), _rollout(7), _rollout(None), _rollout(9), _rollout(None), _rollout(None)]
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5, 2.0, 2.0])
    valid = torch.tensor([True, True, False, True, True, True])
    scores = round_task_scores(results, advantages, valid, num_generations=2)
    assert scores == {7: (2.0, 2), 9: (0.5, 1)}, "the invalid member leaves its group; a taskless group reports none"


def test_plr_swaps_the_round_sampler_for_one_of_its_geometry():
    host = _Host(task_sampling="plr")
    sampler = host._get_train_sampler()
    assert isinstance(sampler, TaskReplaySampler) and sampler is host._task_replay
    reference = _Base()._get_train_sampler()
    assert (sampler.num_tasks, sampler.mini_repeat_count, sampler.batch_size, sampler.repeat_count) == (
        12,
        reference.mini_repeat_count,
        reference.batch_size,
        reference.repeat_count,
    )
    assert len(sampler) == len(reference)
    assert isinstance(_Host()._get_train_sampler(), RepeatSampler), "uniform keeps TRL's sampler"


def test_plr_numbers_the_tasks_and_keeps_hfs_resume_from_skipping_batches():
    host = _Host(task_sampling="plr")
    host._configure_task_replay()
    assert list(host.train_dataset[TASK_INDEX_KEY]) == list(range(12))
    assert host.args.ignore_data_skip
    plain = _Host()
    plain._configure_task_replay()
    assert TASK_INDEX_KEY not in plain.train_dataset.column_names and not plain.args.ignore_data_skip


def test_plr_refuses_a_presharded_split_and_a_dataset_that_has_the_column():
    host = _Host(task_sampling="plr")
    host._dataset_presharded = True
    with pytest.raises(ValueError, match="pre-sharded"):
        host._configure_task_replay()
    host = _Host(task_sampling="plr")
    host.train_dataset = host.train_dataset.add_column(TASK_INDEX_KEY, list(range(12)))
    with pytest.raises(ValueError, match="already has"):
        host._configure_task_replay()


def test_a_training_round_feeds_the_sampler_the_merged_scores():
    host = _Host(task_sampling="plr", plr_inflight_rounds=0)
    sampler = host._get_train_sampler()
    for _ in range(4):
        sampler.draw_round()
    results = [_rollout(3), _rollout(3)]
    host._feed_task_replay(results, torch.tensor([1.0, -1.0]), torch.tensor([True, True]), num_generations=2)
    assert sampler._scores == {3: 1.0}
    _Host()._feed_task_replay(results, torch.tensor([1.0, -1.0]), torch.tensor([True, True]), 2)


def test_the_sampler_state_rides_beside_a_checkpoint_and_restores_before_the_sampler_exists(tmp_path):
    host = _Host(task_sampling="plr")
    sampler = host._get_train_sampler()
    for step in range(5):
        sampler.draw_round()
        sampler.update(dict.fromkeys(range(12), step / 10))
    host._persist_trainer_sidecars(str(tmp_path))
    assert (tmp_path / TASK_REPLAY_FILE).is_file() and host.persisted == str(tmp_path)
    resumed = _Host(task_sampling="plr")
    resumed._restore_trainer_sidecars(str(tmp_path))
    assert resumed.restored == str(tmp_path)
    restored = resumed._get_train_sampler()
    assert resumed._get_train_sampler() is restored, "a second build keeps the run's sampler and its state"
    assert [restored.draw_round() for _ in range(4)] == [sampler.draw_round() for _ in range(4)]
    assert TASK_REPLAY_FILE in RESUME_SIDECAR_FILES, "a checkpoint copy would drop the .pt as a weight file"


def test_a_plr_resume_without_the_sampler_state_is_refused(tmp_path):
    with pytest.raises(ValueError, match="holds no task_replay.pt"):
        _Host(task_sampling="plr")._restore_trainer_sidecars(str(tmp_path))
    _Host()._restore_trainer_sidecars(str(tmp_path))


def test_the_plr_knobs_default_from_the_prefetch_depth_and_are_refused_under_uniform():
    assert AsyncRolloutConfig().task_replay_settings() is None
    assert AsyncRolloutConfig(task_sampling="plr").task_replay_settings().inflight_rounds == 1
    prefetching = AsyncRolloutConfig(task_sampling="plr", rollout_server_configs=_TWO_SERVERS, prefetch_depth=2)
    settings = prefetching.task_replay_settings()
    assert (settings.inflight_rounds, settings.score_ema, settings.temperature, settings.staleness) == (
        3,
        0.8,
        1,
        0.05,
    )
    assert AsyncRolloutConfig(task_sampling="plr", plr_inflight_rounds=0).task_replay_settings().inflight_rounds == 0
    with pytest.raises(ValueError, match="task_sampling is 'uniform'"):
        AsyncRolloutConfig(plr_staleness=0.1)
    with pytest.raises(ValueError, match="score_ema"):
        AsyncRolloutConfig(task_sampling="plr", plr_score_ema=1.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
