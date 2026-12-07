#!/usr/bin/env python
"""checkpoint_dense_rows: each dense row's backbone forward is recomputed in the backward, so the forward keeps only
the rows' inputs and completion hidden states, while the log-probs and every parameter's gradient stay those of the
plain dense path."""

import pytest
import torch

from halo.trainers.grpo.environmental.environmental_rules import reject_inert_row_checkpoint
from tests.cpu.grpo.test_chunked_grpo_logprobs import _ragged_batch, _RealBackboneHarness


def _harness(checkpointed: bool, layer_checkpointing: bool):
    harness = _RealBackboneHarness("eager")
    harness.model.train()
    if layer_checkpointing:
        harness.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    harness._checkpoints_dense_rows = checkpointed
    return harness


def _loss_and_grads(checkpointed: bool, layer_checkpointing: bool):
    input_ids, attention_mask, completion_mask, ltk = _ragged_batch()
    harness = _harness(checkpointed, layer_checkpointing)
    logps, _, _ = harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 1, False)
    (logps * completion_mask).sum().backward()
    grads = {name: p.grad.clone() for name, p in harness.model.named_parameters() if p.grad is not None}
    return logps.detach(), grads


def _rows_saved_elements(checkpointed: bool, layer_checkpointing: bool) -> int:
    """Elements the rows' backbone forwards leave saved for the backward."""
    input_ids, attention_mask, _, ltk = _ragged_batch()
    harness = _harness(checkpointed, layer_checkpointing)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        harness._dense_last_hidden_state(harness.model, input_ids, attention_mask, ltk)
    return sum(saved)


@pytest.mark.parametrize("layer_checkpointing", [False, True], ids=["plain-layers", "reentrant-layer-checkpoints"])
def test_checkpointed_rows_train_exactly_as_the_plain_dense_path(layer_checkpointing):
    plain_logps, plain_grads = _loss_and_grads(False, layer_checkpointing)
    ckpt_logps, ckpt_grads = _loss_and_grads(True, layer_checkpointing)

    torch.testing.assert_close(ckpt_logps, plain_logps, atol=0, rtol=0)
    assert ckpt_grads.keys() == plain_grads.keys() and plain_grads
    for name, grad in plain_grads.items():
        torch.testing.assert_close(ckpt_grads[name], grad, atol=1e-6, rtol=1e-5, msg=name)


@pytest.mark.parametrize("layer_checkpointing", [False, True], ids=["plain-layers", "reentrant-layer-checkpoints"])
def test_checkpointed_rows_leave_only_their_inputs_saved(layer_checkpointing):
    _, attention_mask, _, _ = _ragged_batch()
    row_tokens, rows = int(attention_mask.sum()), attention_mask.size(0)
    assert _rows_saved_elements(False, layer_checkpointing) > 10 * row_tokens
    assert _rows_saved_elements(True, layer_checkpointing) == row_tokens + rows


def test_a_checkpointed_rows_forward_builds_no_graph_inside_it():
    """What a layer keeps beside autograd (an EP layer's dispatch replay) lives only as long as the graph holding it."""
    input_ids, attention_mask, _, ltk = _ragged_batch()
    harness = _harness(True, True)
    hidden, _ = harness._dense_last_hidden_state(harness.model, input_ids, attention_mask, ltk)
    parts = hidden.grad_fn.next_functions
    assert all(fn is None or type(fn).__name__ == "CheckpointFunctionBackward" for fn, _ in parts), parts


def test_no_grad_scoring_runs_no_checkpoint():
    input_ids, attention_mask, _, ltk = _ragged_batch()
    harness = _harness(True, False)
    calls = []
    original = torch.utils.checkpoint.checkpoint

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp, torch.no_grad():
        mp.setattr("halo.trainers.grpo.logprob_scoring.checkpoint", spy)
        harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 1, False)
    assert not calls


@pytest.mark.parametrize(
    ("dense", "packed", "match"),
    [(False, False, "use_chunked_grpo_logprobs"), (True, True, "packed_microbatch_tokens")],
    ids=["padded-rows", "packed-rows"],
)
def test_the_row_checkpoint_is_refused_where_no_row_forwards_alone(dense, packed, match):
    with pytest.raises(ValueError, match=match):
        reject_inert_row_checkpoint(True, dense, packed)
    reject_inert_row_checkpoint(False, dense, packed)
    reject_inert_row_checkpoint(True, True, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
