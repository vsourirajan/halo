#!/usr/bin/env python
"""CPU tests for Sampler Replay (arXiv:2611.41862): STE hidden-state/final/logit replay, equivalence to full-vocab
Score Centering, Activation Trust Weighting (ATW), clipped k3 sampler KL, vLLM runtime capture patch, config/loss
refusals, rollout wire, and server preflight."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import os
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.configs.grpo import SamplerReplayConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.messages import Message
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, turn_from_chat_completion
from halo.environments.rollouts.episode_loop import step_context_from_generation
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_unsupported_sampler_replay,
    reject_unsupported_sampler_replay_loss,
)
from halo.trainers.grpo.environmental.loss.sampler_replay_loss import SamplerReplayMixin
from halo.trainers.grpo.environmental.sampler_replay import (
    AsyncReplayFileCleaner,
    ReplayTurn,
    RolloutSamplerReplay,
    SamplerReplayInjector,
    SamplerReplayPrefetcher,
)
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow, merge_prefix_turn_rows
from halo.trainers.grpo.objective.loss_inputs import IS_SAMPLING_LOGPS_KEY
from halo.trainers.grpo.objective.sampler_replay import (
    SAMPLER_KL_MAX,
    atw_surrogate_logps,
    atw_weights_from_cosine,
    sampler_kl_k3,
    ste_replace,
)
from halo.trainers.grpo.objective.score_centering import centered_logps
from halo.trainers.grpo.rollout.engine_preflight import _probe_sampler_replay
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.repo import REPO_ROOT

_RUNTIME_PATCH_PATH = REPO_ROOT / "docker/vllm/runtime_patches/halo_runtime_sampler_replay.py"


def _load_runtime_patch_module():
    spec = importlib.util.spec_from_file_location("halo_runtime_sampler_replay_test", _RUNTIME_PATCH_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.fc2(F.silu(self.fc1(hidden_states)))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, num_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyDecoderLayer(hidden) for _ in range(num_layers)])
        self.norm = nn.RMSNorm(hidden)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return SimpleNamespace(last_hidden_state=x)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8, num_layers: int = 3):
        super().__init__()
        self.model = _TinyBackbone(vocab, hidden, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = SimpleNamespace(hidden_size=hidden, vocab_size=vocab, num_hidden_layers=num_layers)
        self.base_model = self.model

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor):
        hidden = self.model(input_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(hidden), last_hidden_state=hidden)


def _record_model_trace(
    sampler_model: _TinyCausalLM,
    token_ids: list[int],
    prompt_len: int,
    ring,
    req_id: str,
    key: str,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run ``sampler_model`` in bf16 and write its per-token states into ``ring``."""
    ids = torch.tensor([token_ids], dtype=torch.long)
    x = sampler_model.model.embed_tokens(ids)
    layer_inputs: list[torch.Tensor] = []
    for layer in sampler_model.model.layers:
        layer_inputs.append(x[0].detach().to(torch.bfloat16))
        x = layer(x)
    layer_inputs.append(x[0].detach().to(torch.bfloat16))
    final_all = sampler_model.model.norm(x)[0].detach().to(torch.bfloat16)
    logits_all = sampler_model.lm_head(final_all).detach().to(torch.bfloat16)

    # Prefill prompt_len tokens, then decode one token at a time (matching vLLM step layout).
    ring.capture_step(
        [req_id],
        np.array([0], dtype=np.int64),
        np.array([prompt_len], dtype=np.int64),
        layers=[t[:prompt_len] for t in layer_inputs],
        final=final_all[prompt_len - 1 : prompt_len],
        logits=logits_all[prompt_len - 1 : prompt_len],
        extra_args_by_req={req_id: {"sampler_replay_key": key}},
    )
    for pos in range(prompt_len, len(token_ids) - 1):
        ring.capture_step(
            [req_id],
            np.array([pos], dtype=np.int64),
            np.array([1], dtype=np.int64),
            layers=[t[pos : pos + 1] for t in layer_inputs],
            final=final_all[pos : pos + 1],
            logits=logits_all[pos : pos + 1],
        )
    ring.finish_requests([req_id])
    return layer_inputs, final_all, logits_all


# ---------------------------------------------------------------- Theorem 1 & objective math


def test_logit_ste_replay_matches_full_vocab_score_centering_gradient():
    """Theorem 1 (arXiv:2611.41862): replaying sampler logits via STE gives the exact same gradient -A(e_y - q)
    as full-vocabulary Score Centering."""
    torch.manual_seed(0)
    n, v = 6, 12
    z_trainer_replay = torch.randn(n, v, requires_grad=True)
    z_trainer_sc = z_trainer_replay.detach().clone().requires_grad_(True)
    z_sampler = torch.randn(n, v)
    targets = torch.randint(0, v, (n,))
    advantages = torch.randn(n)

    # STE logit replay: forward uses z_sampler, backward passes identity to z_trainer_replay.
    replayed = ste_replace(z_trainer_replay, torch.arange(n), z_sampler)
    logp_replay = F.log_softmax(replayed, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    (-(advantages * logp_replay).sum()).backward()

    # Full-vocabulary Score Centering via Halo's centered_logps.
    logp_sc_all = F.log_softmax(z_trainer_sc, dim=-1)
    logq_all = F.log_softmax(z_sampler, dim=-1)
    lp_y = logp_sc_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    q_y = logq_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    centered, _ = centered_logps(
        lp_y,
        logp_sc_all,
        q_y,
        logq_all,
        torch.ones(n, v, dtype=torch.bool),
        torch.ones(n, dtype=torch.bool),
        weights="none",
        tis_clip=2.0,
        mis_low=0.5,
        mis_high=5.0,
    )
    (-(advantages * centered).sum()).backward()

    q = F.softmax(z_sampler, dim=-1)
    expected = -advantages.unsqueeze(-1) * (F.one_hot(targets, v).float() - q)
    assert torch.allclose(z_trainer_replay.grad, expected, atol=1e-6)
    assert torch.allclose(z_trainer_replay.grad, z_trainer_sc.grad, atol=1e-5)


def test_final_hidden_replay_recovers_exact_head_gradient_without_storing_logits():
    """Section 5 / 6.1: replaying final hidden state through a shared unquantized head recovers the exact sampler
    head weight gradient -A(e_y - q)(h_sampler)^T without storing [T, V] logits."""
    torch.manual_seed(1)
    n, d, v = 5, 8, 16
    head = nn.Linear(d, v, bias=False)
    h_sampler = torch.randn(n, d)
    h_trainer = torch.randn(n, d, requires_grad=True)
    targets = torch.randint(0, v, (n,))
    advantages = torch.randn(n)

    h_replayed = ste_replace(h_trainer, torch.arange(n), h_sampler)
    logits = head(h_replayed)
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    (-(advantages * logp).sum()).backward()

    q = F.softmax(head(h_sampler).detach(), dim=-1)
    expected_w_grad = (-advantages.unsqueeze(-1) * (F.one_hot(targets, v).float() - q)).T @ h_sampler
    assert torch.allclose(head.weight.grad, expected_w_grad, atol=1e-5)
    assert h_trainer.grad is not None and h_trainer.grad.abs().sum() > 0


def test_atw_weights_and_surrogate_preserve_value_and_scale_gradient():
    lowest = torch.tensor([[1.0, 0.95, 0.85, 0.5]])
    weight, dist = atw_weights_from_cosine(lowest, threshold=0.1)
    assert torch.allclose(dist, torch.tensor([[0.0, 0.05, 0.15, 0.5]]), atol=1e-6)
    assert torch.allclose(weight, torch.tensor([[1.0, 0.5, 0.0, 0.0]]), atol=1e-6)

    # Non-finite cosine on an active token must fail loud.
    with pytest.raises(RuntimeError, match="non-finite"):
        atw_weights_from_cosine(torch.tensor([[float("inf")]]), threshold=0.1, active_mask=torch.tensor([[True]]))
    # Non-finite cosine on an inactive token is masked out cleanly.
    w_masked, d_masked = atw_weights_from_cosine(
        torch.tensor([[float("inf"), 0.95]]), threshold=0.1, active_mask=torch.tensor([[False, True]])
    )
    assert torch.allclose(w_masked, torch.tensor([[1.0, 0.5]]), atol=1e-6)
    assert torch.allclose(d_masked, torch.tensor([[0.0, 0.05]]), atol=1e-6)

    lp = torch.tensor([[-1.2, -0.8, -2.0, -0.4]], requires_grad=True)
    surrogate = atw_surrogate_logps(lp, weight)
    assert torch.equal(surrogate.detach(), lp.detach())
    surrogate.sum().backward()
    assert torch.allclose(lp.grad, weight)


def test_sampler_kl_k3_values_gradient_and_bounds():
    log_p = torch.tensor([-1.0, -0.5, -5.0, 30.0], requires_grad=True)
    log_q = torch.tensor([-1.0, -1.0, -1.0, 0.0])
    k3 = sampler_kl_k3(log_p, log_q)
    assert torch.isclose(k3[0], torch.tensor(0.0), atol=1e-6)
    assert k3[1] > 0.0
    assert torch.isclose(k3[3], torch.tensor(SAMPLER_KL_MAX))
    k3[:3].sum().backward()
    expected_grad = (log_p[:3].detach() - log_q[:3]).exp() - 1.0
    assert torch.allclose(log_p.grad[:3], expected_grad, atol=1e-5)


# ---------------------------------------------------------------- End-to-end ring -> file -> prefetcher -> injector


@pytest.mark.parametrize("mode", ["dense", "dense_checkpointed", "packed", "padded"])
def test_end_to_end_layers_final_replay_and_atw_across_forward_layouts(tmp_path, mode):
    """Record BF16 hidden states from a perturbed sampler into sparse files via SamplerReplayRing, stream them back
    via SamplerReplayPrefetcher, replay via SamplerReplayInjector, and verify exact bit overwrite, non-zero gradients
    through STE, and exact ATW cosine tracking (including under reentrant gradient checkpointing)."""
    runtime_mod = _load_runtime_patch_module()
    torch.manual_seed(7)
    vocab, hidden, num_layers = 16, 8, 3
    trainer_model = _TinyCausalLM(vocab, hidden, num_layers).to(torch.bfloat16)
    sampler_model = _TinyCausalLM(vocab, hidden, num_layers).to(torch.bfloat16)
    sampler_model.load_state_dict(trainer_model.state_dict())
    with torch.no_grad():
        for p in sampler_model.parameters():
            p.add_(0.25 * torch.randn_like(p))

    fields = ("layers", "final")
    ring = runtime_mod.SamplerReplayRing(
        fields,
        layer_capacity=64,
        sample_capacity=16,
        max_len=32,
        num_layers=num_layers,
        hidden_size=hidden,
        vocab_size=vocab,
        device=torch.device("cpu"),
    )

    seq0 = [1, 2, 3, 4, 5, 6]  # p=3, c=3
    seq1 = [7, 8, 9, 10, 11]  # p=2, c=3
    key0 = str(tmp_path / "req0")
    key1 = str(tmp_path / "req1")
    layers0, final0, _ = _record_model_trace(sampler_model, seq0, 3, ring, "r0", key0)
    layers1, final1, _ = _record_model_trace(sampler_model, seq1, 2, ring, "r1", key1)
    ring.drain()

    replay = RolloutSamplerReplay(
        turns=[ReplayTurn(key0, 3, 3, 3), ReplayTurn(key1, 2, 3, 2)],
        fields=fields,
        max_prompt_len=3,
        max_completion_len=3,
        span_lens=[6, 5],
    )
    injector = SamplerReplayInjector(trainer_model, fields, atw_threshold=0.5)
    prefetcher = SamplerReplayPrefetcher(
        fields=fields, num_layers=num_layers, hidden_size=hidden, vocab_size=vocab, device=torch.device("cpu")
    )
    layout = "dense" if mode == "dense_checkpointed" else mode
    prefetcher.schedule_round(replay, [[0, 1]], layout)
    loaded = prefetcher.acquire(replay, [0, 1], layout)
    injector.arm(loaded)

    try:
        if layout == "dense":
            outs = []
            for row_idx, seq, c_len in ((0, seq0, 3), (1, seq1, 3)):
                ids = torch.tensor([seq], dtype=torch.long)

                def _run(row_ids, ridx=row_idx, clen=c_len):
                    with injector.select_row(ridx):
                        return trainer_model.model(row_ids).last_hidden_state[0, -clen - 1 : -1]

                if mode == "dense_checkpointed":
                    carrier = torch.ones((), requires_grad=True)
                    out = checkpoint(lambda a, _c: _run(a), ids, carrier, use_reentrant=True)
                else:
                    out = _run(ids)
                outs.append(out)
            # Replayed final hidden states must match the sampler's BF16 bits bit-for-bit.
            assert torch.equal(outs[0].detach(), final0[2:5])
            assert torch.equal(outs[1].detach(), final1[1:4])
            logits_out = trainer_model.lm_head(torch.cat(outs, dim=0))
        elif layout == "packed":
            packed_ids = torch.tensor([seq0 + seq1], dtype=torch.long)
            h_packed = trainer_model.model(packed_ids).last_hidden_state[0]
            assert torch.equal(h_packed[2:5].detach(), final0[2:5])
            assert torch.equal(h_packed[6 + 1 : 6 + 4].detach(), final1[1:4])
            logits_out = trainer_model.lm_head(torch.cat([h_packed[2:5], h_packed[7:10]], dim=0))
        else:
            # Left-padded prompts: row0=[1,2,3,4,5,6], row1=[0,7,8,9,10,11]
            padded_ids = torch.tensor([seq0, [0, *seq1]], dtype=torch.long)
            h_padded = trainer_model.model(padded_ids).last_hidden_state
            assert torch.equal(h_padded[0, 2:5].detach(), final0[2:5])
            assert torch.equal(h_padded[1, 2:5].detach(), final1[1:4])
            logits_out = trainer_model.lm_head(h_padded[:, 2:5, :])

        atw = injector.consume_atw(2, 3, torch.device("cpu"), torch.ones(2, 3, dtype=torch.bool))
        assert atw is not None
        assert torch.isfinite(atw.distance).all()
        assert (atw.distance > 0).any(), "perturbed sampler weights must produce nonzero layer cosine distance"
        assert ((atw.weight >= 0) & (atw.weight <= 1)).all()

        # Backward (including reentrant checkpoint recomputation) must populate non-zero grads on every layer.
        logits_out.float().sum().backward()
        for layer in trainer_model.model.layers:
            assert layer.fc1.weight.grad is not None and layer.fc1.weight.grad.abs().sum() > 0
            assert layer.fc2.weight.grad is not None and layer.fc2.weight.grad.abs().sum() > 0
    finally:
        injector.close()
        prefetcher.close()

    cleaner = AsyncReplayFileCleaner()
    cleaner.delete_keys(replay.keys(), replay.fields)
    cleaner.wait()
    assert not os.path.exists(f"{key0}.layers")
    assert not os.path.exists(f"{key1}.final")


def test_vllm_runtime_ring_preemption_skip_and_prefix_cache_gap_refusal(tmp_path):
    runtime_mod = _load_runtime_patch_module()
    ring = runtime_mod.SamplerReplayRing(
        ("layers", "final"),
        layer_capacity=32,
        sample_capacity=8,
        max_len=16,
        num_layers=2,
        hidden_size=4,
        vocab_size=8,
        device=torch.device("cpu"),
    )
    key = str(tmp_path / "preempt")
    orig_layers = [torch.full((4, 4), float(i + 1), dtype=torch.bfloat16) for i in range(3)]
    orig_final = torch.full((1, 4), 9.0, dtype=torch.bfloat16)
    ring.capture_step(
        ["r1"],
        np.array([0]),
        np.array([4]),
        layers=orig_layers,
        final=orig_final,
        extra_args_by_req={"r1": {"sampler_replay_key": key}},
    )
    # Recompute positions 0..3 after preemption plus new position 4: positions 0..3 must keep original values!
    recomp_layers = [torch.full((5, 4), 99.0, dtype=torch.bfloat16) for _ in range(3)]
    for t in recomp_layers:
        t[4] = 5.0
    ring.capture_step(
        ["r1"],
        np.array([0]),
        np.array([5]),
        layers=recomp_layers,
        final=torch.full((1, 4), 10.0, dtype=torch.bfloat16),
    )
    # A prefix-cache gap (starting at 7 when recorded up to 5) must raise loudly.
    with pytest.raises(RuntimeError, match="prefix caching"):
        ring.capture_step(
            ["r1"],
            np.array([7]),
            np.array([1]),
            layers=[torch.zeros(1, 4, dtype=torch.bfloat16) for _ in range(3)],
            final=torch.zeros(1, 4, dtype=torch.bfloat16),
        )
    ring.finish_requests(["r1"])

    raw = np.fromfile(f"{key}.layers", dtype=np.int16).reshape(16, 3, 4)
    loaded = torch.from_numpy(raw).view(torch.bfloat16)
    assert torch.all(loaded[:4, 0] == 1.0), "recomputed positions must not overwrite original forward pass"
    assert torch.all(loaded[4, 0] == 5.0), "new position 4 must be written"


def test_vllm_runtime_protocol_and_serving_patches(tmp_path, monkeypatch):
    runtime_mod = _load_runtime_patch_module()
    monkeypatch.setenv(runtime_mod.ENV_VAR, "layers,final")

    class _FakeSP:
        def __init__(self, temperature=1.0):
            self.temperature = temperature
            self.top_p = 1.0
            self.top_k = -1
            self.min_p = 0.0
            self.presence_penalty = 0.0
            self.frequency_penalty = 0.0
            self.repetition_penalty = 1.0
            self.logit_bias = None
            self.allowed_token_ids = None
            self.bad_words = []
            self.min_tokens = 0
            self.extra_args = None

    class _FakeRequest:
        def __init__(self, key=None, fields=None):
            self.sampler_replay_key = key
            self.sampler_replay_fields = fields

        def to_sampling_params(self):
            return _FakeSP()

    class _FakeChoice:
        def __init__(self):
            self.sampler_replay_key = None

    class _FakeServing:
        async def chat_completion_full_generator(self, request):
            return SimpleNamespace(choices=[_FakeChoice()])

    proto_mod = types.ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
    proto_mod.ChatCompletionRequest = _FakeRequest
    proto_mod.ChatCompletionResponseChoice = _FakeChoice
    serving_mod = types.ModuleType("vllm.entrypoints.openai.chat_completion.serving")
    serving_mod.OpenAIServingChat = _FakeServing
    monkeypatch.setitem(sys.modules, runtime_mod._PROTOCOL_MOD, proto_mod)
    monkeypatch.setitem(sys.modules, runtime_mod._SERVING_MOD, serving_mod)

    runtime_mod.apply()
    runtime_mod.apply()  # idempotent

    key = str(tmp_path / "turn_a")
    req = _FakeRequest(key=key, fields=["layers", "final"])
    sp = req.to_sampling_params()
    assert sp.extra_args["sampler_replay_key"] == key

    # Requesting a field the server was not launched with must raise.
    with pytest.raises(ValueError, match="missing"):
        _FakeRequest(key=key, fields=["logits"]).to_sampling_params()

    # Choice echoes sampler_replay_key only once the files exist on disk.
    serving = _FakeServing()
    resp_missing = asyncio.run(serving.chat_completion_full_generator(req))
    assert resp_missing.choices[0].sampler_replay_key is None

    (tmp_path / "turn_a.layers").write_bytes(b"1234")
    (tmp_path / "turn_a.final").write_bytes(b"1234")
    resp_ready = asyncio.run(serving.chat_completion_full_generator(req))
    assert resp_ready.choices[0].sampler_replay_key == key


# ---------------------------------------------------------------- Mixin KL + ATW integration


def test_sampler_replay_mixin_adds_kl_penalty_and_supports_3d_score_centering_logps():
    class _Base:
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            logps, _, _ = self._get_per_token_logps_and_entropies(
                model, inputs["input_ids"], inputs["attention_mask"], 2, compute_entropy=True
            )
            lp = logps[..., 0] if logps.ndim == 3 else logps
            loss = -lp.mean()
            return (loss, {"lp": lp}) if return_outputs else loss

        def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
            return self._fake_logps, None, None

    class _Host(SamplerReplayMixin, _Base):
        pass

    host = _Host()
    host._sampler_kl_coef = 0.25
    host._sampler_replay_metrics = WorldMetrics()
    host.loss_type = "dapo"
    host.accelerator = SimpleNamespace(num_processes=1)
    host.current_gradient_accumulation_steps = 1

    # 3D logps (e.g. ScoreCentering + sampler_kl_coef): column 0 is sampled token logp.
    lp = torch.tensor([[[-0.5, -1.0], [-0.2, -2.0]]], requires_grad=True)
    host._fake_logps = lp
    inputs = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "completion_mask": torch.ones(1, 2, dtype=torch.long),
        "num_items_in_batch": torch.tensor(2.0),
        IS_SAMPLING_LOGPS_KEY: torch.tensor([[-1.0, -0.2]]),
    }
    loss = host.compute_loss(SimpleNamespace(training=True), inputs)
    expected_kl = sampler_kl_k3(lp[..., 0].detach(), inputs[IS_SAMPLING_LOGPS_KEY]).mean()
    expected_loss = -lp[..., 0].detach().mean() + 0.25 * expected_kl
    assert torch.isclose(loss.detach(), expected_loss, atol=1e-6)
    loss.backward()
    # Gradient at token 1 (where p == q) has zero KL contribution; token 0 has positive KL grad (p/q - 1) * 0.25 / 2.
    assert lp.grad[0, 0, 0] > lp.grad[0, 1, 0]


# ---------------------------------------------------------------- Config, wire, refusals, preflight


def test_config_validation_and_refusals():
    # Valid configs pass.
    cfg = AsyncRolloutConfig(
        sampler_replay=["layers", "final"],
        sampler_replay_atw_threshold=0.1,
        use_chunked_grpo_logprobs=True,
        train_on_sampled_tokens=True,
    )
    reject_unsupported_sampler_replay(cfg)
    built = cfg.build_sampler_replay_config()
    assert built == SamplerReplayConfig(fields=("layers", "final"), atw_threshold=0.1)

    # Unknown field, duplicates, ATW without layers, negative sampler_kl_coef fail at parse.
    with pytest.raises(ValueError, match="unknown field"):
        AsyncRolloutConfig(sampler_replay=["bogus"])
    with pytest.raises(ValueError, match="duplicate"):
        AsyncRolloutConfig(sampler_replay=["final", "final"])
    with pytest.raises(ValueError, match="requires 'layers'"):
        AsyncRolloutConfig(sampler_replay=["final"], sampler_replay_atw_threshold=0.1)
    with pytest.raises(ValueError, match="sampler_kl_coef"):
        AsyncRolloutConfig(sampler_kl_coef=-0.01)

    # Backend, chunked+logits, score_centering overlap, non-identity logits, KL with final/logits refused.
    with pytest.raises(ValueError, match="rollout_backend"):
        reject_unsupported_sampler_replay(AsyncRolloutConfig(sampler_replay=["final"], rollout_backend="sglang"))
    with pytest.raises(ValueError, match="use_chunked_grpo_logprobs: true"):
        reject_unsupported_sampler_replay(
            AsyncRolloutConfig(
                sampler_replay=["logits"],
                use_chunked_grpo_logprobs=True,
                rollout_temperature=1.0,
                rollout_top_p=1.0,
            )
        )
    with pytest.raises(ValueError, match="score_centering_top_k"):
        reject_unsupported_sampler_replay(
            AsyncRolloutConfig(sampler_replay=["final"], score_centering_top_k=16, use_chunked_grpo_logprobs=True)
        )
    with pytest.raises(ValueError, match="non-identity sampler"):
        reject_unsupported_sampler_replay(
            AsyncRolloutConfig(sampler_replay=["logits"], use_chunked_grpo_logprobs=False, rollout_top_p=0.95)
        )
    with pytest.raises(ValueError, match="identically zero"):
        reject_unsupported_sampler_replay(AsyncRolloutConfig(sampler_replay=["final"], sampler_kl_coef=0.01))

    # ATW loss-level refusals.
    args_ok = SimpleNamespace(num_iterations=1, beta=0.0, importance_sampling_level="token")
    reject_unsupported_sampler_replay_loss(built, args_ok, misaligned_accumulation=False, score_centering_top_k=None)
    with pytest.raises(ValueError, match=r"num_iterations=2.*beta=0.04.*score_centering_top_k=16"):
        reject_unsupported_sampler_replay_loss(
            built,
            SimpleNamespace(num_iterations=2, beta=0.04, importance_sampling_level="sequence"),
            misaligned_accumulation=True,
            score_centering_top_k=16,
        )


def test_engine_wire_turn_row_merge_guard_and_preflight_probe(tmp_path):
    cfg = RolloutConfig(
        backend="vllm",
        temperature=1.0,
        top_p=1.0,
        max_tokens=4,
        capture_token_ids=True,
        capture_sampler_replay=("layers", "final"),
        sampler_replay_dir=str(tmp_path),
    )
    payload = build_payload([{"role": "user", "content": "hi"}], cfg)
    key = payload["sampler_replay_key"]
    assert key.startswith(str(tmp_path))
    assert payload["sampler_replay_fields"] == ["layers", "final"]

    reply = {
        "choices": [
            {
                "message": {"content": "ok"},
                "logprobs": {"content": [{"token": "token_id:7", "logprob": -0.1}]},
                "finish_reason": "stop",
                "sampler_replay_key": key,
            }
        ],
        "prompt_token_ids": [1, 2],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
    }
    turn = turn_from_chat_completion(reply, cfg)
    assert turn.sampler_replay_key == key
    assert turn.sampler_replay_prompt_tokens == 2
    ctx = step_context_from_generation(None, turn)
    assert ctx["sampler_replay_key"] == key
    msg = Message.assistant("ok", sampler_replay_key=key, sampler_replay_prompt_tokens=2)
    assert "sampler_replay_key" not in msg.to_dict()

    # Rows carrying sampler_replay must not be folded by merge_prefix_turn_rows.
    r1 = TurnRow(torch.tensor([1, 2]), torch.tensor([3]), torch.tensor([1]), None, None, sampler_replay=(key, 2))
    r2 = TurnRow(
        torch.tensor([1, 2, 3, 4]), torch.tensor([5]), torch.tensor([1]), None, None, sampler_replay=(key + "b", 4)
    )
    assert len(merge_prefix_turn_rows([r1, r2], cap=None)) == 2

    # Preflight probe: refuses prefix caching for layers, passes when files written, refuses when files missing.
    class _StubClient:
        BACKEND_KEY = "vllm"

        def __init__(self, *, prefix_caching: bool = False, write_files: bool = True, echo_key: bool = True):
            self._prefix_caching = prefix_caching
            self._write_files = write_files
            self._echo_key = echo_key

        def served_model_id(self) -> str:
            return "stub-model"

        def request(self, method: str, path: str, **kwargs):
            if path == "/server_info":
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"vllm_config": {"cache_config": {"enable_prefix_caching": self._prefix_caching}}},
                )
            body = kwargs["json"]
            k = body["sampler_replay_key"]
            if self._write_files:
                os.makedirs(os.path.dirname(k), exist_ok=True)
                for f in body["sampler_replay_fields"]:
                    Path(f"{k}.{f}").write_bytes(b"0123")
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {
                    "choices": [
                        {
                            "message": {"content": "a"},
                            "logprobs": {"content": [{"token": "token_id:1", "logprob": -0.1}]},
                            "finish_reason": "stop",
                            "sampler_replay_key": k if self._echo_key else None,
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

    assert _probe_sampler_replay(_StubClient(), ("layers", "final"), str(tmp_path)) is None
    assert "prefix caching" in _probe_sampler_replay(_StubClient(prefix_caching=True), ("layers",), str(tmp_path))
    assert "missing" in _probe_sampler_replay(_StubClient(write_files=False), ("final",), str(tmp_path))
    assert "sampler_replay_key" in _probe_sampler_replay(_StubClient(echo_key=False), ("final",), str(tmp_path))

    # An ftruncate-only sparse hole (all zero bytes) must also be refused by preflight.
    class _SparseHoleClient(_StubClient):
        def request(self, method: str, path: str, **kwargs):
            if path == "/server_info":
                return super().request(method, path, **kwargs)
            body = kwargs["json"]
            k = body["sampler_replay_key"]
            os.makedirs(os.path.dirname(k), exist_ok=True)
            for f in body["sampler_replay_fields"]:
                fd = os.open(f"{k}.{f}", os.O_WRONLY | os.O_CREAT, 0o644)
                os.ftruncate(fd, 16)
                os.close(fd)
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {
                    "choices": [
                        {
                            "message": {"content": "a"},
                            "logprobs": {"content": [{"token": "token_id:1", "logprob": -0.1}]},
                            "finish_reason": "stop",
                            "sampler_replay_key": k,
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

    assert "unwritten" in _probe_sampler_replay(_SparseHoleClient(), ("final",), str(tmp_path))


def test_trainer_and_script_wire_sampler_replay_gates():
    def _called(method) -> set[str]:
        src = textwrap.dedent(inspect.getsource(method))
        return {
            n.func.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }

    trainer = DistributedAsyncEnvironmentalGRPOTrainer
    assert "reject_unsupported_sampler_replay" in _called(trainer._configure_rollout_state)
    assert "reject_unsupported_sampler_replay_loss" in _called(trainer._configure_sampler_replay)

    first_line = {}
    for node in ast.walk(ast.parse((REPO_ROOT / "scripts/training/grpo/environmental.py").read_text())):
        if isinstance(node, ast.Call):
            first_line.setdefault(ast.unparse(node.func), node.lineno)
    assert first_line["reject_unsupported_sampler_replay"] < first_line["verify_server_flags"]
    assert first_line["reject_unsupported_sampler_replay"] < first_line["load_model_and_tokenizer"]


def test_logits_replay_handles_logits_to_keep_sliced_head_and_kwarg_layers(tmp_path):
    """Padded ``logits`` replay adjusts indices when TRL slices hidden states to ``logits_to_keep + 1`` before
    ``lm_head``, and ``layers`` pre-hooks handle decoder layers called with keyword ``hidden_states=...``."""
    torch.manual_seed(23)
    mod = _load_runtime_patch_module()
    vocab, hidden, n_layers = 12, 8, 2
    model = _TinyCausalLM(vocab=vocab, hidden=hidden, num_layers=n_layers).to(torch.bfloat16)

    key = str(tmp_path / "sliced_req")
    ring = mod.SamplerReplayRing(
        ("layers", "logits"),
        layer_capacity=32,
        sample_capacity=16,
        max_len=16,
        num_layers=n_layers,
        hidden_size=hidden,
        vocab_size=vocab,
        device=torch.device("cpu"),
    )
    prompt_len, comp_len = 4, 2
    # Prefill prompt (positions 0..3) and decode 1 token (position 4); sampling positions are 3 and 4.
    layer_rec = torch.randn(5, n_layers + 1, hidden, dtype=torch.bfloat16)
    logit_rec = torch.randn(2, vocab, dtype=torch.bfloat16)
    ring.capture_step(
        ["r0"],
        np.array([0]),
        np.array([4]),
        layers=layer_rec[:4],
        logits=logit_rec[:1],
        extra_args_by_req={"r0": {"sampler_replay_key": key}},
        stop_info_by_req={"r0": (2, {99})},
        flush_async=True,
    )
    ring.capture_step(
        ["r0"],
        np.array([4]),
        np.array([1]),
        layers=layer_rec[4:5],
        logits=logit_rec[1:2],
        stop_info_by_req={"r0": (2, {99})},
        flush_async=True,
    )
    # wait_if_sampled_done flushes & waits as soon as max_tokens=2 is reached, before finish_requests arrives.
    ring.wait_if_sampled_done(["r0"], [[1]])
    ring.wait_if_sampled_done(["r0"], [[2]])
    assert Path(f"{key}.logits").stat().st_size > 0
    ring.finish_requests(["r0"])

    replay = RolloutSamplerReplay(
        turns=[ReplayTurn(key, prompt_len, comp_len, prompt_len)],
        fields=("layers", "logits"),
        max_prompt_len=prompt_len,
        max_completion_len=comp_len,
    )
    injector = SamplerReplayInjector(model, ("layers", "logits"))
    prefetcher = SamplerReplayPrefetcher(
        fields=("layers", "logits"), num_layers=n_layers, hidden_size=hidden, vocab_size=vocab, device=torch.device("cpu")
    )
    try:
        loaded = prefetcher.acquire(replay, [0], "padded")
        injector.arm(loaded)
        # Forward with keyword hidden_states and logits_to_keep + 1 slicing before lm_head.
        ids = torch.randint(0, vocab, (1, prompt_len + comp_len))
        h = model.model.embed_tokens(ids)
        for layer in model.model.layers:
            h = layer(hidden_states=h)
        h = model.model.norm(h)
        sliced_logits = model.lm_head(h[:, -(comp_len + 1) :])
        torch.testing.assert_close(sliced_logits[0, :comp_len], logit_rec, atol=0.0, rtol=0.0)
    finally:
        injector.close()
        prefetcher.close()


def test_sampler_replay_mixin_preserves_files_across_num_iterations(tmp_path):
    """Under ``num_iterations > 1``, replay files stay alive through all iterations and are released only at round end."""

    class _Base:
        def training_step(self, model, inputs, num_items_in_batch=None):
            self._step += 1
            return torch.tensor(1.0)

    class _Harness(SamplerReplayMixin, _Base):
        pass

    h = _Harness()
    h._step = 0
    h.num_iterations = 2
    h.args = SimpleNamespace(steps_per_generation=2)
    h._metrics = {"train": {}}
    h._sampler_replay_metrics = None
    h._sampler_replay_injector = None
    h._sampler_replay_prefetcher = None
    h._sampler_replay_cleaner = None
    sentinel = RolloutSamplerReplay(turns=[], fields=("final",), max_prompt_len=2, max_completion_len=2)
    h._rollout_sampler_replay = sentinel

    # Iteration 1 (steps 1, 2): replay must remain alive.
    h.training_step(None, {})
    h.training_step(None, {})
    assert h._rollout_sampler_replay is sentinel

    # Iteration 2 (steps 3, 4): released after step 4 (2 * 2).
    h.training_step(None, {})
    assert h._rollout_sampler_replay is sentinel
    h.training_step(None, {})
    assert h._rollout_sampler_replay is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
