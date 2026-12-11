#!/usr/bin/env python
"""Routing replay under ``checkpoint_dense_rows``: a row checkpoint's backward recompute replays that row's own armed
selections, so the parameter gradient is the plain dense path's."""

import pytest
import torch
from torch import nn

from halo.trainers.grpo.environmental.routing_replay import RoutingReplayMixin
from halo.trainers.grpo.logprob_scoring import ChunkedGRPOLogprobsMixin, dense_row_spans
from tests.common.routing import bare_replay_injector, distinct_expert_picks
from tests.cpu.grpo.test_chunked_grpo_logprobs import _ragged_batch, _RealBackboneHarness

TOP_K, EXPERTS = 2, 8


class _RoutedRowsHarness(RoutingReplayMixin, ChunkedGRPOLogprobsMixin):
    """Each row's hidden state is the sum of per-expert weights at the selections its routing replay hands out."""

    def __init__(self, checkpointed: bool):
        self.model = nn.Module().train()
        self.expert_weight = nn.Parameter(torch.arange(1.0, EXPERTS + 1.0))
        self._routing_injector = bare_replay_injector(layers=1, top_k=TOP_K, num_experts=EXPERTS)
        self._checkpoints_dense_rows = checkpointed

    def _get_last_hidden_state(self, model, input_ids, attention_mask, logits_to_keep):
        natural = torch.arange(TOP_K).expand(input_ids.size(1), TOP_K)
        picks = self._routing_injector.layers[0]._apply_routing_replay(natural)
        return self.expert_weight[picks].sum(-1).reshape(1, -1, 1)


def _ragged_rows():
    """Three rows of different real lengths (7, 4, 5), so any row reading another's slice reads other experts."""
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 0]])
    masks = distinct_expert_picks((3, 7), 1, TOP_K, EXPERTS, torch.Generator().manual_seed(0)).long()
    masks.masked_fill_(~attention_mask.bool()[:, :, None, None], -1)
    return torch.ones_like(attention_mask), attention_mask, masks


def _expert_grad(checkpointed: bool) -> torch.Tensor:
    input_ids, attention_mask, masks = _ragged_rows()
    harness = _RoutedRowsHarness(checkpointed)
    spans, _ = dense_row_spans(attention_mask)
    harness._routing_injector.arm(masks, spans)
    hidden, widths = harness._dense_last_hidden_state(None, input_ids, attention_mask, 3)
    weights = torch.arange(1.0, hidden.size(0) + 1.0).reshape(-1, 1)
    (hidden * weights).sum().backward()
    harness._routing_injector.disarm()
    return harness.expert_weight.grad


def test_checkpointed_rows_replay_their_own_routing_in_the_backward():
    torch.testing.assert_close(_expert_grad(True), _expert_grad(False), atol=0, rtol=0)


def test_chunked_scoring_seeks_each_row_by_its_index_in_the_scored_batch():
    """Scoring forwards a micro-batch in chunks of the scoring batch size, while the mask is armed over all its rows."""
    input_ids, attention_mask, _, ltk = _ragged_batch()
    harness = _RealBackboneHarness("eager")
    seeks = []
    harness._seek_routing_replay_row = lambda row, tokens: seeks.append((row, tokens))
    with torch.no_grad():
        harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 1, False)
    assert seeks == [(row, hi - lo) for row, (lo, hi) in enumerate(dense_row_spans(attention_mask)[0])]


def test_a_row_forward_whose_length_differs_from_its_armed_slice_raises():
    _, attention_mask, masks = _ragged_rows()
    injector = bare_replay_injector(layers=1, top_k=TOP_K, num_experts=EXPERTS)
    injector.arm(masks, dense_row_spans(attention_mask)[0])
    with pytest.raises(RuntimeError, match="armed slice"):
        injector.seek_row(1, 5)


def test_a_paused_forward_leaves_the_cursor_where_it_was():
    _, attention_mask, masks = _ragged_rows()
    injector = bare_replay_injector(layers=1, top_k=TOP_K, num_experts=EXPERTS)
    injector.arm(masks, dense_row_spans(attention_mask)[0])
    injector.seek_row(2, 5)
    with injector.paused():
        injector.seek_row(0, 1)
    assert injector.layers[0]._forced_cursor == 11


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
