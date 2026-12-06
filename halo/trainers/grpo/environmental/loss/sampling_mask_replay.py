"""Sampler-cut replay in the environmental GRPO loss forward: the train micro-batch's kept sets arm the chunked head,
so the policy the loss trains is the one the sampler drew from, renormalized over what its top-k/top-p cut kept."""

from collections.abc import Mapping

import torch

from halo.trainers.grpo.objective.sampling_mask import SUPPORT_IDS_KEY


class SamplingMaskReplayMixin:
    """Mixed in ahead of ``ScoreCenteringMixin``. The host provides ``async_config`` and calls
    :meth:`_configure_sampling_mask_replay` once the model is placed. The no-grad passes arm their rows' kept sets
    themselves (``StepBatchMixin._scored_rows``); this arms the loss forward's."""

    _replays_sampling_mask = False
    _replay_batch: Mapping | None = None

    def _configure_sampling_mask_replay(self) -> None:
        """COLLECTIVE under the replay, as it warms the multi-target head form in both the gradient and the no-grad
        shape."""
        self._replays_sampling_mask = self.async_config.sampling_mask_replay == "rollout"
        if not self._replays_sampling_mask or not torch.cuda.is_available():
            return
        keep = 4
        ids = torch.zeros(2, 2 * keep, dtype=torch.long, device=self.accelerator.device)
        support = torch.zeros(2, keep, self.async_config.rollout_top_k, dtype=torch.int32, device=ids.device)
        for compute_entropy in (True, False):
            with self._scoring_over_support(support):
                self._warm_scoring_pass(ids, keep, compute_entropy=compute_entropy)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """A train micro-batch's loss forward reads its kept sets off ``inputs``."""
        if not (self._replays_sampling_mask and model.training and isinstance(inputs, dict)):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        self._replay_batch = inputs
        try:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        finally:
            self._replay_batch = None

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
        """TRL's one grad-enabled scoring call with entropy is the loss forward; every other call passes through with
        whatever its caller armed."""
        batch = self._replay_batch
        if batch is None or not (torch.is_grad_enabled() and kwargs.get("compute_entropy")):
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
            )
        if SUPPORT_IDS_KEY not in batch:
            raise RuntimeError(
                f"sampling_mask_replay found no {SUPPORT_IDS_KEY!r} in the loss batch: the rollout did not carry the "
                "sampler's kept sets to the loss forward."
            )
        with self._scoring_over_support(batch[SUPPORT_IDS_KEY]):
            return super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, *args, **kwargs
            )
