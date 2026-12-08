"""Quantize a PTPC online-FP8 expert bank in two batched calls instead of two per expert: every row takes its own
scale in both the dynamic per-token kernel (w13) and the per-channel divide (w2), so flattening the experts into rows
gives the same bytes. vLLM runs this after every weight update of an online-quantized MoE layer."""

import logging

logger = logging.getLogger(__name__)


def apply() -> None:
    from vllm import _custom_ops as ops  # noqa: PLC0415 — vLLM-only lazy import
    from vllm.model_executor.layers.quantization.online import fp8  # noqa: PLC0415
    from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: PLC0415
        amax_for_moe_weight_quant,
        weight_amax,
    )

    def process_weights_after_loading(self, layer) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        experts, n_w13, k_w13 = layer.w13_weight.shape
        _, n_w2, k_w2 = layer.w2_weight.shape
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        w2_amax = amax_for_moe_weight_quant(weight_amax(layer.w2_weight, dim=-1, keepdim=True), self.moe.tp_size)
        w2_scale = fp8._fp8_channel_scale(w2_amax)
        w13, w13_scale = ops.scaled_fp8_quant(
            layer.w13_weight.reshape(experts * n_w13, k_w13), scale=None, use_per_token_if_dynamic=True
        )
        w2 = fp8._fp8_quant_per_channel(layer.w2_weight.reshape(experts * n_w2, k_w2), w2_scale.reshape(-1, 1))
        self._setup_kernel(
            layer,
            w13.view(experts, n_w13, k_w13),
            w2.view(experts, n_w2, k_w2),
            w13_scale.view(experts, n_w13, 1),
            w2_scale,
            w13_input_scale=None,
            w2_input_scale=None,
        )
        layer._already_called_process_weights_after_loading = True

    fp8.Fp8PtpcOnlineMoEMethod.process_weights_after_loading = process_weights_after_loading
    logger.info("Halo batched PTPC online-FP8 expert quantization applied")
