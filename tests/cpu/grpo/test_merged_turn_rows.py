#!/usr/bin/env python
"""merge_prefix_turn_rows: a turn whose engine prompt extends the previous row's prompt and sampled ids folds into it,
the tokens between them masked, so each trained token keeps the context it was sampled in and the trained-token count is
unchanged; anything else starts a new row."""

import asyncio
import types

import pytest
import torch

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.environmental_rules import reject_unmergeable_turn_rows
from halo.trainers.grpo.environmental.trajectory_tokenize import (
    MERGED_TURN_ROWS_FRAC_KEY,
    TurnRow,
    merge_prefix_turn_rows,
)
from tests.common.world_metrics import flushed_metrics
from tests.cpu.grpo.test_env_trainer_row_paths import _trainer
from tests.cpu.grpo.test_organization_rows import _organization_episode, _tokenizer_host


def _row(prompt, completion, logps=True, negative_only=False):
    return TurnRow(
        prompt_ids=torch.tensor(prompt),
        completion_ids=torch.tensor(completion),
        loss_mask=torch.ones(len(completion), dtype=torch.long),
        sampling_logps=torch.full((len(completion),), -0.5) if logps else None,
        turn_routing=None,
        negative_only=negative_only,
    )


def _trained_contexts(rows):
    """Each trained token with the ids that precede it in its row: what the loss scores it under."""
    out = []
    for row in rows:
        ids = torch.cat([row.prompt_ids, row.completion_ids]).tolist()
        start = len(row.prompt_ids)
        out += [(tuple(ids[: start + j]), ids[start + j]) for j in range(len(row.completion_ids)) if row.loss_mask[j]]
    return out


def test_a_turn_extending_the_previous_row_folds_in_with_the_gap_masked():
    first = _row([1, 2], [3, 4])
    second = _row([1, 2, 3, 4, 9, 9], [5])
    (merged,) = merge_prefix_turn_rows([first, second], cap=None)

    assert merged.prompt_ids.tolist() == [1, 2]
    assert merged.completion_ids.tolist() == [3, 4, 9, 9, 5]
    assert merged.loss_mask.tolist() == [1, 1, 0, 0, 1]
    assert merged.sampling_logps.tolist() == [-0.5, -0.5, 0.0, 0.0, -0.5]
    assert _trained_contexts([merged]) == _trained_contexts([first, second])


@pytest.mark.parametrize(
    "second",
    [
        _row([1, 2, 3, 7, 9], [5]),
        _row([1, 2, 3], [5]),
        _row([1, 2, 3, 4, 9], [5], negative_only=True),
        _row([1, 2, 3, 4, 9], [5], logps=False),
    ],
    ids=["re-rendered-turn", "shorter-prompt", "untrainable-tag", "no-sampling-logps"],
)
def test_a_turn_that_does_not_extend_the_row_exactly_starts_a_new_one(second):
    assert len(merge_prefix_turn_rows([_row([1, 2], [3, 4]), second], cap=None)) == 2


def test_a_fold_past_the_row_cap_starts_a_new_row():
    rows = [_row([1, 2], [3, 4]), _row([1, 2, 3, 4, 9], [5])]
    assert len(merge_prefix_turn_rows(rows, cap=5)) == 2
    assert len(merge_prefix_turn_rows(rows, cap=6)) == 1


def test_an_organizations_rows_fold_per_agent_and_train_the_same_tokens_in_the_same_contexts():
    env, result = asyncio.run(_organization_episode())
    rows = _tokenizer_host(env)._tokenize_trajectory_turns(result)
    merged = merge_prefix_turn_rows(rows, cap=None)

    assert len(merged) < len(rows)
    assert _trained_contexts(merged) == _trained_contexts(rows)
    assert sum(len(r.prompt_ids) + len(r.completion_ids) for r in merged) < sum(
        len(r.prompt_ids) + len(r.completion_ids) for r in rows
    )


def test_the_round_logs_how_many_turn_rows_folded():
    def turn(prompt, completion):
        return Message.assistant("a", token_ids=completion, prompt_token_ids=prompt)

    result = RolloutResult(
        prompt="q",
        trajectory=Trajectory(messages=[Message.user("q"), turn([1, 2], [3, 4]), turn([1, 2, 3, 4, 8], [5])]),
    )
    off, on = _trainer(), _trainer(merge=True)
    assert [len(rows) for rows in off._tokenize_step_rows([result])] == [2]
    assert [len(rows) for rows in on._tokenize_step_rows([result])] == [1]
    assert flushed_metrics(on)[MERGED_TURN_ROWS_FRAC_KEY] == [0.5]
    assert MERGED_TURN_ROWS_FRAC_KEY not in flushed_metrics(off)


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo"])
def test_merging_is_refused_under_a_per_row_loss(loss_type):
    cfg = types.SimpleNamespace(merge_prefix_turn_rows=True, train_on_sampled_tokens=True)
    with pytest.raises(ValueError, match="averages each row"):
        reject_unmergeable_turn_rows(cfg, types.SimpleNamespace(loss_type=loss_type))
    reject_unmergeable_turn_rows(cfg, types.SimpleNamespace(loss_type="cispo"))


def test_merging_is_refused_without_per_turn_rows():
    cfg = types.SimpleNamespace(merge_prefix_turn_rows=True, train_on_sampled_tokens=False)
    with pytest.raises(ValueError, match="train_on_sampled_tokens"):
        reject_unmergeable_turn_rows(cfg, types.SimpleNamespace(loss_type="dapo"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
