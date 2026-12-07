"""Sampler Replay, Activation Trust Weighting (ATW) and sampler KL regularization in the environmental GRPO loss
forward: read-ahead prefetching, STE hook arming through backward, ATW surrogate weighting and world metrics."""

from __future__ import annotations

import contextlib
import logging
import os
import uuid
from collections.abc import Mapping
from typing import Literal

import torch

from halo.configs.grpo import SamplerReplayConfig
from halo.env import sampler_replay_dir
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.environmental.environmental_rules import reject_unsupported_sampler_replay_loss
from halo.trainers.grpo.environmental.sampler_replay import (
    AsyncReplayFileCleaner,
    RolloutSamplerReplay,
    SamplerReplayInjector,
    SamplerReplayPrefetcher,
)
from halo.trainers.grpo.objective.loss_inputs import IS_SAMPLING_LOGPS_KEY
from halo.trainers.grpo.objective.sampler_replay import (
    ATW_METRIC_PREFIX,
    SAMPLER_REPLAY_METRIC_PREFIX,
    SAMPLER_REPLAY_ROWS_KEY,
    AtwResult,
    atw_surrogate_logps,
    sampler_kl_k3,
)
from halo.trainers.grpo.rounds.packed_rounds import SLOT_IS_ACTIVE_KEY
from halo.trainers.metrics.token_metrics import effective_loss_mask
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


class SamplerReplayMixin:
    """Mixed in alongside ``ScoreCenteringMixin`` and ahead of ``ProtectedTokenEntropyMixin``.

    The host provides ``async_config`` and calls :meth:`_configure_sampler_replay` once the model is placed."""

    _sampler_replay_config: SamplerReplayConfig | None = None
    _sampler_kl_coef: float = 0.0
    _sampler_replay_run_dir: str | None = None
    _sampler_replay_injector: SamplerReplayInjector | None = None
    _sampler_replay_prefetcher: SamplerReplayPrefetcher | None = None
    _sampler_replay_cleaner: AsyncReplayFileCleaner | None = None
    _rollout_sampler_replay: RolloutSamplerReplay | None = None
    _sampler_replay_metrics: WorldMetrics | None = None
    _sampler_replay_batch: Mapping | None = None
    _pending_sampler_kl: torch.Tensor | None = None

    def _configure_sampler_replay(self) -> None:
        """Build the Sampler Replay injector, read-ahead prefetcher, file cleaner, and run directory."""
        cfg = self.async_config
        self._sampler_replay_config = cfg.build_sampler_replay_config()
        self._sampler_kl_coef = float(cfg.sampler_kl_coef)
        reject_unsupported_sampler_replay_loss(
            self._sampler_replay_config,
            self.args,
            misaligned_accumulation=self._misaligned_accumulation,
            score_centering_top_k=cfg.score_centering_top_k,
        )
        if self._sampler_replay_config is None and self._sampler_kl_coef == 0.0:
            return
        self._sampler_replay_metrics = WorldMetrics()
        if self._sampler_replay_config is None:
            return
        run_tag = broadcast_from_rank0(os.environ.get("SLURM_JOB_ID") or f"run-{uuid.uuid4().hex[:12]}")
        self._sampler_replay_run_dir = os.path.join(sampler_replay_dir(), str(run_tag))
        self._sampler_replay_injector = SamplerReplayInjector(
            self.model,
            self._sampler_replay_config.fields,
            atw_threshold=self._sampler_replay_config.atw_threshold,
        )
        self._sampler_replay_prefetcher = SamplerReplayPrefetcher(
            fields=self._sampler_replay_config.fields,
            num_layers=self._sampler_replay_injector.num_layers,
            hidden_size=self._sampler_replay_injector.hidden_size,
            vocab_size=self._sampler_replay_injector.vocab_size,
            device=self.accelerator.device,
        )
        self._sampler_replay_cleaner = AsyncReplayFileCleaner()
        if is_global_main_process():
            logger.info(
                "Sampler Replay active: fields=%s, atw_threshold=%s, sampler_kl_coef=%g, dir=%s",
                list(self._sampler_replay_config.fields),
                self._sampler_replay_config.atw_threshold,
                self._sampler_kl_coef,
                self._sampler_replay_run_dir,
            )

    def _sampler_replay_layout_mode(self) -> Literal["dense", "packed", "padded"]:
        if self._packs_microbatches:
            return "packed"
        if self._trains_rows_densely:
            return "dense"
        return "padded"

    def _sampler_replay_row(self, row_index: int) -> contextlib.AbstractContextManager[None]:
        injector = self._sampler_replay_injector
        if injector is None or not injector.is_armed:
            return contextlib.nullcontext()
        return injector.select_row(row_index)

    def _prepare_inputs(self, generation_batch):
        """When TRL starts a fresh generation round or a new iteration over ``_buffered_inputs``, start read-ahead
        prefetching in active micro-batch order."""
        prev = self._buffered_inputs
        inputs = super()._prepare_inputs(generation_batch)
        new_iter = self._buffered_inputs is not prev or (
            self._step % max(1, int(self.args.steps_per_generation)) == 0
        )
        if (
            self._sampler_replay_prefetcher is not None
            and self._rollout_sampler_replay is not None
            and self.model.training
            and new_iter
            and self._buffered_inputs
        ):
            row_lists = [
                mb[SAMPLER_REPLAY_ROWS_KEY].tolist()
                for mb in self._buffered_inputs
                if isinstance(mb, dict) and SAMPLER_REPLAY_ROWS_KEY in mb and mb.get(SLOT_IS_ACTIVE_KEY, True)
            ]
            if row_lists:
                self._sampler_replay_prefetcher.schedule_round(
                    self._rollout_sampler_replay, row_lists, self._sampler_replay_layout_mode()
                )
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Arm Sampler Replay tensors ahead of the loss forward and add the optional sampler-KL penalty."""
        active_replay = (
            self._sampler_replay_injector is not None
            and self._sampler_replay_prefetcher is not None
            and self._rollout_sampler_replay is not None
            and model.training
            and isinstance(inputs, dict)
            and SAMPLER_REPLAY_ROWS_KEY in inputs
        )
        active_kl = self._sampler_kl_coef > 0.0 and model.training and isinstance(inputs, dict)
        if not active_replay and not active_kl:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        if active_replay:
            row_ids = inputs[SAMPLER_REPLAY_ROWS_KEY].tolist()
            loaded = self._sampler_replay_prefetcher.acquire(
                self._rollout_sampler_replay, row_ids, self._sampler_replay_layout_mode()
            )
            self._sampler_replay_injector.arm(loaded)
        self._sampler_replay_batch = inputs
        self._pending_sampler_kl = None
        try:
            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        finally:
            self._sampler_replay_batch = None
        kl_loss = self._pending_sampler_kl
        self._pending_sampler_kl = None
        if kl_loss is not None:
            if return_outputs:
                loss, outputs = result
                return loss + self._sampler_kl_coef * kl_loss, outputs
            return result + self._sampler_kl_coef * kl_loss
        return result

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        """Intercept the grad-enabled loss forward to compute sampler KL and apply ATW surrogate weights."""
        scored = super()._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
        )
        batch = self._sampler_replay_batch
        if batch is None or not (torch.is_grad_enabled() and kwargs.get("compute_entropy")):
            return scored
        logps = scored[0]
        loss_mask = effective_loss_mask(batch).bool()
        if self._sampler_kl_coef > 0.0:
            self._pending_sampler_kl = self._compute_sampler_kl_loss(logps, batch, loss_mask)
        if (
            self._sampler_replay_injector is not None
            and self._sampler_replay_config is not None
            and self._sampler_replay_config.atw_threshold is not None
        ):
            atw = self._sampler_replay_injector.consume_atw(
                logps.size(0), logps.size(1), logps.device, loss_mask
            )
            if atw is not None:
                self._record_atw_metrics(atw, loss_mask)
                logps = atw_surrogate_logps(logps, atw.weight)
                return (logps, *scored[1:])
        return scored

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Disarm replay hooks after backward (reentrant GC recomputation needs them) and flush/delete at round end."""
        try:
            loss = super().training_step(model, inputs, num_items_in_batch)
        finally:
            if self._sampler_replay_injector is not None:
                self._sampler_replay_injector.disarm()
        if self._step % self.args.steps_per_generation == 0 and self._sampler_replay_metrics is not None:
            self._sampler_replay_metrics.flush(self._metrics["train"])
        round_steps = self.args.steps_per_generation * max(1, int(getattr(self, "num_iterations", 1)))
        if self._step % round_steps == 0:
            self._release_round_sampler_replay()
        return loss

    def _compute_sampler_kl_loss(
        self, logps: torch.Tensor, batch: Mapping, loss_mask: torch.Tensor
    ) -> torch.Tensor:
        if IS_SAMPLING_LOGPS_KEY not in batch:
            raise RuntimeError(
                f"sampler_kl_coef={self._sampler_kl_coef} found no {IS_SAMPLING_LOGPS_KEY!r} in the loss batch: "
                "the rollout did not carry the sampler's token log-probs to the loss forward."
            )
        log_q = batch[IS_SAMPLING_LOGPS_KEY]
        lp_y = logps[..., 0] if logps.ndim == 3 else logps
        valid = loss_mask & torch.isfinite(log_q)
        k3 = sampler_kl_k3(lp_y, torch.where(valid, log_q, lp_y.detach()))
        masked_sum = (k3 * valid.to(k3.dtype)).sum()
        if self._sampler_replay_metrics is not None:
            self._sampler_replay_metrics.fraction(
                f"{SAMPLER_REPLAY_METRIC_PREFIX}/sampler_kl_loss",
                (k3.detach().double() * valid.double()).sum(),
                valid.sum(),
            )
        loss_type = getattr(self, "loss_type", "dapo")
        num_items = batch.get("num_items_in_batch")
        if loss_type in ("dapo", "cispo") and num_items is not None:
            world = max(1, self.accelerator.num_processes)
            denom = num_items.to(k3.dtype).clamp_min(1.0) / world
            return masked_sum / denom
        grad_accum = max(1, int(getattr(self, "current_gradient_accumulation_steps", 1)))
        return masked_sum / valid.sum().to(k3.dtype).clamp_min(1.0) / grad_accum

    def _record_atw_metrics(self, atw: AtwResult, loss_mask: torch.Tensor) -> None:
        if self._sampler_replay_metrics is None:
            return
        world = self._sampler_replay_metrics
        count = loss_mask.sum()
        d = atw.distance.double()
        w = atw.weight.double()
        world.fraction(f"{ATW_METRIC_PREFIX}/distance_mean", torch.where(loss_mask, d, 0.0).sum(), count)
        world.fraction(
            f"{ATW_METRIC_PREFIX}/distance_log10_mean",
            torch.where(loss_mask, d.clamp_min(1e-12).log10(), 0.0).sum(),
            count,
        )
        world.fraction(f"{ATW_METRIC_PREFIX}/weight_mean", torch.where(loss_mask, w, 0.0).sum(), count)
        world.fraction(f"{ATW_METRIC_PREFIX}/zeroed_frac", (loss_mask & (atw.weight == 0)).sum(), count)
        world.fraction(f"{ATW_METRIC_PREFIX}/full_frac", (loss_mask & (atw.weight > 0.99)).sum(), count)
        world.fraction(
            f"{ATW_METRIC_PREFIX}/worst_layer_mean",
            torch.where(loss_mask, atw.worst_layer.double(), 0.0).sum(),
            count,
        )
        max_d = torch.where(loss_mask, atw.distance, 0.0).amax() if loss_mask.any() else torch.zeros((), device=d.device)
        world.max(f"{ATW_METRIC_PREFIX}/distance_max", max_d)

    def _release_round_sampler_replay(self) -> None:
        if self._sampler_replay_prefetcher is not None:
            self._sampler_replay_prefetcher.clear()
        replay = self._rollout_sampler_replay
        self._rollout_sampler_replay = None
        if replay is not None and self._sampler_replay_cleaner is not None:
            self._sampler_replay_cleaner.delete_keys(replay.keys(), replay.fields)

    def _cleanup_sampler_replay(self) -> None:
        self._release_round_sampler_replay()
        if self._sampler_replay_prefetcher is not None:
            self._sampler_replay_prefetcher.close()
        if self._sampler_replay_injector is not None:
            self._sampler_replay_injector.close()
        if self._sampler_replay_cleaner is not None:
            self._sampler_replay_cleaner.wait()
