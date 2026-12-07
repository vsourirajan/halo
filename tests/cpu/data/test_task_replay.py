"""Prioritized level replay over a dataset's tasks: TRL's RepeatSampler layout, unseen tasks first, replay weighted by
score rank and staleness, the rounds in flight left out, EMA scores, ranks shared by ties, and a state that resumes the
same draws."""

import io
from collections import Counter

import pytest
import torch
from trl.trainer.utils import RepeatSampler

from halo.data.task_replay import TaskReplaySampler, TaskReplaySettings


def _sampler(num_tasks: int = 12, *, batch_size: int = 3, seed: int = 0, **settings) -> TaskReplaySampler:
    return TaskReplaySampler(
        num_tasks,
        mini_repeat_count=2,
        batch_size=batch_size,
        repeat_count=4,
        seed=seed,
        settings=TaskReplaySettings(**settings),
    )


def _rounds(indices: list[int], *, batch_size: int = 3, mini: int = 2, repeat: int = 4) -> list[tuple[int, ...]]:
    """Each round's tasks, checked to repeat as RepeatSampler's layout does."""
    block = batch_size * mini * repeat
    rounds = []
    for start in range(0, len(indices), block):
        chunk = indices[start : start + block]
        tasks = tuple(chunk[: batch_size * mini : mini])
        assert chunk == [task for _ in range(repeat) for task in tasks for _ in range(mini)], chunk
        rounds.append(tasks)
    return rounds


def test_it_yields_the_repeat_samplers_layout_and_length():
    sampler = _sampler()
    indices = list(sampler)
    reference = RepeatSampler(list(range(12)), mini_repeat_count=2, batch_size=3, repeat_count=4, shuffle=False)
    assert len(indices) == len(sampler) == len(reference)
    assert all(len(set(tasks)) == 3 for tasks in _rounds(indices))


def test_every_task_is_drawn_once_before_any_is_replayed():
    sampler = _sampler(inflight_rounds=0)
    first = [task for tasks in _rounds(list(sampler)) for task in tasks]
    assert sorted(first) == list(range(12))


def test_the_rounds_in_flight_are_not_drawn_again():
    sampler = _sampler(inflight_rounds=2)
    for _ in range(4):
        sampler.draw_round()
    for _ in range(40):
        recent = set(sampler._inflight[-1]) | set(sampler._inflight[-2])
        assert not recent & set(sampler.draw_round())


def test_replay_prefers_the_tasks_the_policy_still_learns_from():
    """Two of 30 tasks still move the policy; uniform replay would draw them a fifteenth of the time."""
    sampler = _sampler(30, batch_size=3, inflight_rounds=0, staleness=0.0)
    for _ in range(10):
        sampler.draw_round()
    sampler.update({task: (1.0 if task < 2 else 0.0) for task in range(30)})
    drawn = Counter(task for _ in range(300) for task in sampler.draw_round())
    assert (drawn[0] + drawn[1]) / sum(drawn.values()) > 3 * 2 / 30, drawn


def test_staleness_alone_weighs_the_longest_waiting_tasks_most():
    sampler = _sampler(9, batch_size=3, inflight_rounds=0, staleness=1.0)
    first, second, third = sampler.draw_round(), sampler.draw_round(), sampler.draw_round()
    weights = sampler.replay_weights(list(first) + list(third))
    assert min(weights[:3]) > max(weights[3:]), "the oldest round weighs most"
    assert len(set(first + second + third)) == 9


def test_tied_scores_share_their_rank_so_no_index_is_preferred():
    sampler = _sampler(6, batch_size=3, inflight_rounds=0, staleness=0.0)
    sampler.draw_round()
    sampler.draw_round()
    weights = sampler.replay_weights(list(range(6)))
    assert max(weights) == pytest.approx(min(weights))


def test_a_score_blends_its_newest_value_by_the_ema_weight():
    sampler = _sampler(score_ema=0.8)
    sampler.update({0: 1.0})
    sampler.update({0: 0.0})
    assert sampler._scores[0] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="score of task 1"):
        sampler.update({1: float("nan")})


def test_a_saved_state_resumes_the_same_draws():
    sampler = _sampler(seed=3)
    for step in range(6):
        sampler.draw_round()
        sampler.update(dict.fromkeys(range(12), step / 10))
    buffer = io.BytesIO()
    torch.save(sampler.state_dict(), buffer)
    buffer.seek(0)
    resumed = _sampler(seed=99)
    resumed.load_state_dict(torch.load(buffer, weights_only=True))
    assert [resumed.draw_round() for _ in range(5)] == [sampler.draw_round() for _ in range(5)]
    with pytest.raises(ValueError, match="dataset it saved"):
        _sampler(13).load_state_dict(sampler.state_dict())


def test_two_ranks_with_one_state_draw_alike():
    """What makes PLR safe under data parallelism: every rank folds in the same merged scores."""
    first, second = _sampler(seed=5), _sampler(seed=5)
    for step in range(8):
        assert first.draw_round() == second.draw_round()
        scores = {task: (task * step) % 7 / 7 for task in range(12)}
        first.update(scores)
        second.update(scores)


@pytest.mark.parametrize(
    "settings",
    [{"score_ema": 0.0}, {"score_ema": 1.5}, {"temperature": 0.0}, {"staleness": -0.1}, {"inflight_rounds": -1}],
)
def test_settings_outside_their_range_are_refused(settings):
    with pytest.raises(ValueError, match="TaskReplaySettings"):
        TaskReplaySettings(**settings)


def test_a_round_that_cannot_be_filled_says_why():
    sampler = _sampler(6, batch_size=3, inflight_rounds=2)
    sampler.draw_round()
    sampler.draw_round()
    with pytest.raises(ValueError, match="still in flight"):
        sampler.draw_round()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
