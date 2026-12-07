#!/usr/bin/env python
"""The sampler-cut replay: every chunked scoring pass renormalizes the policy over the engine's kept set, on every row
path and through the gradient; vLLM's flat candidates parse with the cut's removed slots unused; the config, rules and
batch fence refuse what the replay cannot read; Gemma 4's sibling router replays through its EP layer, and rollout
replay of it is refused only on the backend that returns none of its routing."""

import base64
import types
from typing import get_args

import numpy as np
import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.environments.episodes.candidate_logprobs import parse_vllm_candidates
from halo.environments.rollout_config import RolloutBackend
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_unreplayable_rollout_routing,
    reject_unsupported_sampling_mask_replay,
    reject_unsupported_score_centering,
)
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer
from halo.trainers.grpo.logprob_scoring import renormalize_over_support
from halo.trainers.grpo.objective.sampling_mask import support_ids, support_stats
from tests.common.chunked_logprobs import EmbeddingBackboneHarness

VOCAB, KEPT = 40, 5


def _batch():
    # Row 0 is full; row 1 has a left pad and a right pad, so its real completion is 2 of 4 positions.
    input_ids = torch.tensor([[11, 12, 13, 21, 22, 23, 24], [0, 14, 15, 25, 26, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0, 0]])
    completion = input_ids[:, -4:]
    generator = torch.Generator().manual_seed(3)
    # Distinct ids per position, as an engine's top-k are, the sampled token always kept and first.
    support = torch.empty(2, 4, KEPT, dtype=torch.int32)
    for row in range(2):
        for position in range(4):
            sampled = int(completion[row, position])
            others = [int(t) for t in torch.randperm(VOCAB, generator=generator) if int(t) != sampled]
            support[row, position] = torch.tensor([sampled, *others[: KEPT - 1]])
    # Position (0, 1) keeps two tokens; position (0, 2) carries no kept set.
    support[0, 1, 2:] = -1
    support[0, 2] = -1
    return input_ids, attention_mask, support, 4


def _reference(harness, input_ids, support, ltk):
    """The policy renormalized over each position's kept set, from the full logits, and the full log-probs."""
    hidden = harness.embed(input_ids)[:, :-1, :][:, -ltk:, :]
    logits = harness.model.lm_head(hidden)
    kept = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, support.clamp_min(0).long(), support >= 0)
    truncated = torch.log_softmax(logits.masked_fill(~kept, -torch.inf), -1)
    full = torch.log_softmax(logits, -1)
    sampled = input_ids[:, -ltk:].unsqueeze(-1)
    has = (support >= 0).any(-1)
    return torch.where(has, truncated.gather(-1, sampled).squeeze(-1), full.gather(-1, sampled).squeeze(-1))


@pytest.mark.parametrize(("attn_impl", "batch_size"), [("sdpa", 2), ("sdpa", 1), ("flash_attention_4", 2)])
def test_the_scorer_returns_the_policy_renormalized_over_the_kept_set_on_every_row_path(attn_impl, batch_size):
    input_ids, attention_mask, support, ltk = _batch()
    harness = EmbeddingBackboneHarness(attn_impl)
    plain, _, _ = harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, batch_size, False)
    with harness._scoring_over_support(support):
        logps, _, _ = harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, batch_size, False)
    assert logps.shape == (2, ltk), "the support's own columns are dropped unless centering armed them"
    real = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    expected = _reference(harness, input_ids, support, ltk)
    torch.testing.assert_close(logps[real], expected[real])
    torch.testing.assert_close(logps[0, 2], plain[0, 2], msg="a position without a kept set keeps its full log-prob")
    assert (logps[real] > plain[real] - 1e-6).all(), "renormalizing over a subset never lowers a kept token's log-prob"
    assert not torch.allclose(logps[real], plain[real]), "the replay must change the log-probs or nothing is tested"


def test_the_gradient_is_the_truncated_policys():
    input_ids, attention_mask, support, ltk = _batch()
    harness = EmbeddingBackboneHarness("sdpa")
    with harness._scoring_over_support(support):
        logps, _, _ = harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 2, False)
    logps[0].sum().backward()
    replayed = harness.model.lm_head.weight.grad.clone()
    harness.model.zero_grad()
    _reference(harness, input_ids, support, ltk)[0].sum().backward()
    torch.testing.assert_close(replayed, harness.model.lm_head.weight.grad)
    assert torch.isfinite(replayed).all()


def test_a_row_without_support_keeps_a_finite_gradient():
    logps = torch.randn(3, 1 + KEPT, requires_grad=True)
    targets = torch.full((3, 1 + KEPT), -1)
    targets[:, 0] = 7
    targets[0, 1:3] = torch.tensor([7, 9])
    out = renormalize_over_support(logps, targets)
    out[:, 0].sum().backward()
    assert torch.isfinite(logps.grad).all(), "logsumexp over an all-masked row must not leak a NaN gradient"
    torch.testing.assert_close(out[1:], logps[1:].detach())


def test_centering_candidates_must_be_the_support_and_then_come_back_renormalized():
    input_ids, attention_mask, support, ltk = _batch()
    harness = EmbeddingBackboneHarness("sdpa")
    with harness._scoring_over_support(support), harness._scoring_with_candidates(support):
        logps, _, _ = harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 2, False)
    assert logps.shape == (2, ltk, 1 + KEPT)
    mass = torch.where(support[0, 0] >= 0, logps[0, 0, 1:].exp(), 0.0).sum()
    torch.testing.assert_close(mass, torch.tensor(1.0), msg="the kept set holds all of the renormalized mass")
    with harness._scoring_over_support(support), harness._scoring_with_candidates(support.clone()):
        with pytest.raises(RuntimeError, match="armed different ids"):
            harness._chunked_logps_impl(harness.model, input_ids, attention_mask, ltk, 2, False)


# --- vLLM's flat candidates -------------------------------------------------------------------------------------


def _flat(ids: np.ndarray, logps: np.ndarray) -> dict:
    return {
        "ids": base64.b64encode(ids.astype("<i4").tobytes()).decode(),
        "logprobs": base64.b64encode(logps.astype("<f4").tobytes()).decode(),
        "shape": list(ids.shape),
    }


def test_vllm_flat_candidates_parse_with_the_cuts_removed_slots_unused():
    ids = np.array([[5, 6, 7], [8, 9, 10]])
    logps = np.array([[-0.1, -2.4, -np.inf], [-0.5, -1.0, -3.0]], dtype=np.float32)
    parsed = parse_vllm_candidates(_flat(ids, logps), tokens=2, k=4)
    assert parsed.ids.tolist() == [[5, 6, -1, -1], [8, 9, 10, -1]]
    assert np.isneginf(parsed.logps[0, 2:]).all() and parsed.logps[1, 2] == pytest.approx(-3.0)
    narrow = parse_vllm_candidates(_flat(ids, logps), tokens=2, k=2)
    assert narrow.ids.tolist() == [[5, 6], [8, 9]]


@pytest.mark.parametrize(
    "flat",
    [None, {"ids": "", "logprobs": "", "shape": [3, 3]}, {"ids": 1, "logprobs": "", "shape": [2, 3]}],
    ids=["absent", "covers another turn", "malformed"],
)
def test_vllm_flat_candidates_that_do_not_cover_the_turn_read_as_none(flat):
    assert parse_vllm_candidates(flat, tokens=2, k=3) is None


# --- the kept set and the batch fence ---------------------------------------------------------------------------


def _host(top_k: int = 3):
    return types.SimpleNamespace(
        _batch_errors=BatchBuildFence(),
        _world_metrics=types.SimpleNamespace(fraction=lambda *args: None),
        async_config=types.SimpleNamespace(rollout_top_k=top_k),
    )


def _step(logps: torch.Tensor) -> types.SimpleNamespace:
    ids = torch.tensor([[[4, 5, 6], [7, 8, 9]]], dtype=torch.int32)
    return types.SimpleNamespace(
        support_ids=support_ids(ids, logps),
        topk_logps=logps,
        completion_ids=torch.tensor([[4, 9]]),
        tool_mask=torch.ones(1, 2, dtype=torch.bool),
    )


def test_the_kept_set_drops_the_cuts_removed_candidates_and_counts_its_mass():
    logps = torch.log(torch.tensor([[[0.7, 0.3, 0.0], [0.5, 0.25, 0.25]]]))
    step = _step(logps)
    assert step.support_ids.tolist() == [[[4, 5, -1], [7, 8, 9]]]
    stats = support_stats(step.support_ids, step.topk_logps, step.completion_ids, step.tool_mask)
    assert int(stats.positions) == 2 and int(stats.kept) == 5
    assert float(stats.sampler_mass) == pytest.approx(2.0) and int(stats.mass_off) == 0
    assert int(stats.sampled_outside) == 0
    host = _host()
    Trainer._record_support(host, step)


def test_kept_sets_that_are_not_the_renormalized_cut_fail_the_batch_fence():
    # An engine reporting log-probs from before the cut: the kept candidates hold well under all the mass.
    logps = torch.log(torch.tensor([[[0.4, 0.1, 0.05], [0.2, 0.1, 0.1]]]))
    with pytest.raises(ValueError, match="do not sum to a sampler mass of 1"):
        Trainer._record_support(_host(), _step(logps))


# --- the config and the rules -----------------------------------------------------------------------------------


def test_the_replay_needs_a_top_k_and_no_reshaping_filter():
    with pytest.raises(ValueError, match="rollout_top_k is off"):
        AsyncRolloutConfig(sampling_mask_replay="rollout")
    with pytest.raises(ValueError, match="rollout_min_p=0.05"):
        AsyncRolloutConfig(sampling_mask_replay="rollout", rollout_top_k=8, rollout_min_p=0.05)
    with pytest.raises(ValueError, match="differs from rollout_top_k=8"):
        AsyncRolloutConfig(sampling_mask_replay="rollout", rollout_top_k=8, score_centering_top_k=4)
    config = AsyncRolloutConfig(sampling_mask_replay="rollout", rollout_top_k=8, rollout_top_p=0.95)
    assert config.candidate_logprobs_width() == 8
    assert config.get_rollout_config(in_process_group=False).capture_candidate_logprobs == 8
    assert AsyncRolloutConfig(score_centering_top_k=4).candidate_logprobs_width() == 4
    assert AsyncRolloutConfig().candidate_logprobs_width() == 0


def test_the_replay_is_refused_off_vllm_and_beside_what_scores_another_layout():
    reject_unsupported_sampling_mask_replay(
        AsyncRolloutConfig(sampling_mask_replay="rollout", rollout_top_k=8, use_chunked_grpo_logprobs=True)
    )
    sglang = AsyncRolloutConfig(
        sampling_mask_replay="rollout", rollout_top_k=8, rollout_backend="sglang", use_chunked_grpo_logprobs=True
    )
    with pytest.raises(ValueError, match="rollout_backend: 'sglang'"):
        reject_unsupported_sampling_mask_replay(sglang)
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs: false"):
        reject_unsupported_sampling_mask_replay(AsyncRolloutConfig(sampling_mask_replay="rollout", rollout_top_k=8))


def test_score_centering_runs_on_vllm_and_over_a_cut_only_under_the_replay():
    plain = {"rollout_top_p": 1.0, "use_chunked_grpo_logprobs": True, "score_centering_top_k": 8}
    reject_unsupported_score_centering(AsyncRolloutConfig(**plain))
    cut = {**plain, "rollout_top_p": 0.95, "rollout_top_k": 8}
    with pytest.raises(ValueError, match="a filtered sampler"):
        reject_unsupported_score_centering(AsyncRolloutConfig(**cut))
    reject_unsupported_score_centering(AsyncRolloutConfig(**cut, sampling_mask_replay="rollout"))


# --- Gemma 4's sibling router -----------------------------------------------------------------------------------


def _router_and_layer(experts: int = 6, top_k: int = 2):
    config = Gemma4TextConfig(hidden_size=16, num_experts=experts, top_k_experts=top_k, rms_norm_eps=1e-6)
    torch.manual_seed(0)
    router = Gemma4TextRouter(config)
    with torch.no_grad():
        router.per_expert_scale.uniform_(0.5, 1.5)
    layer = object.__new__(EPGemma4MoELayer)
    torch.nn.Module.__init__(layer)
    layer._forced_topk_indices, layer._forced_cursor, layer._forced_consumed_total = None, 0, 0
    layer._replay_flip_counts = None
    layer.install_sibling_router_replay(router)
    return router, layer


def test_an_unarmed_router_is_untouched_and_a_natural_slot_reproduces_it():
    router, layer = _router_and_layer()
    assert layer.top_k == 2
    hidden = torch.randn(5, 16)
    _, weights, indices = router(hidden)
    layer._forced_topk_indices = torch.full((5, 2), -1)
    _, natural_weights, natural_indices = router(hidden)
    assert torch.equal(natural_indices, indices)
    torch.testing.assert_close(natural_weights, weights, rtol=0, atol=0)


def test_an_armed_router_gates_the_forced_picks_from_its_live_probabilities():
    router, layer = _router_and_layer()
    hidden = torch.randn(5, 16)
    probs, _, natural = router(hidden)
    forced = torch.stack([(natural[:, 0] + 1) % 6, (natural[:, 0] + 2) % 6], dim=-1)
    layer._forced_topk_indices = forced
    probs, weights, indices = router(hidden)
    assert torch.equal(indices.long(), forced)
    picked = probs.gather(-1, forced)
    torch.testing.assert_close(weights, picked / picked.sum(-1, keepdim=True) * router.per_expert_scale[forced])
    weights.sum().backward()
    assert router.proj.weight.grad.abs().sum() > 0, "the replayed gates must keep the router's gradient live"
    flipped, total = layer._replay_flip_counts.tolist()
    assert total == 5 and flipped == 5


def test_rollout_replay_of_gemma_is_refused_on_sglang_with_the_reason():
    assert EPGemma4MoELayer.FAMILY.supports_routing_replay
    with pytest.raises(ValueError, match="on sglang: .*num_experts_per_tok"):
        reject_unreplayable_rollout_routing({EPGemma4MoELayer.FAMILY}, "sglang")


def test_rollout_replay_of_gemma_passes_on_vllm():
    """vLLM's capturer reads Gemma 4's ``top_k_experts`` and its custom router reaches the capture hook."""
    reject_unreplayable_rollout_routing({EPGemma4MoELayer.FAMILY}, "vllm")


def test_every_rollout_replay_refusal_names_rollout_backends_and_says_why():
    """The gate compares these names with ``rollout_backend``, so a misspelt one would lift the refusal silently."""
    families = {cls.FAMILY for cls in set(MOE_LAYER_MAP.values())}
    for family in families:
        assert bool(family.rollout_routing_replay_refusal) == bool(family.rollout_routing_replay_refused_backends)
    named = {backend for family in families for backend in family.rollout_routing_replay_refused_backends}
    unknown = sorted(named - set(get_args(RolloutBackend)))
    assert not unknown, f"not rollout backends: {unknown}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
