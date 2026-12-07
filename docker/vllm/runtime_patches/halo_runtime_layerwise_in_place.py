"""Load every layer with no quantization pass after loading (no quant method, or an unquantized linear, whose
post-load pass does nothing on CUDA) in place on a weight update. vLLM's layerwise reload would move it to the meta
device, buffer each load, replay them into fresh storage and copy that back: the same values, at a cost vLLM's next
receive waits on. Such a layer takes the path the image's reload patch gives direct-copy layers: real storage, no
wrapper, skipped by finalize. Attention layers layerwise finalizes last stay on its path, as do embeddings and LM
heads, which carry their own quant method. ``HALO_VLLM_LAYERWISE_IN_PLACE=0`` leaves every layer to it."""

import logging
import os

logger = logging.getLogger(__name__)

_IN_PLACE_QUANT_METHODS = frozenset({"UnquantizedLinearMethod"})


def apply() -> None:
    if os.environ.get("HALO_VLLM_LAYERWISE_IN_PLACE", "1") == "0":
        return
    from vllm.model_executor.model_loader.reload import layerwise  # noqa: PLC0415 — vLLM-only lazy import

    restore, wrap = layerwise.restore_layer_on_meta, layerwise.initialize_online_processing

    def in_place(layer) -> bool:
        if layerwise.is_deferred_attention_layer(layer):
            return False
        quant_method = getattr(layer, "quant_method", None)
        return quant_method is None or type(quant_method).__name__ in _IN_PLACE_QUANT_METHODS

    def restore_layer_on_meta(layer, info):
        if not in_place(layer):
            restore(layer, info)

    def initialize_online_processing(layer):
        if not in_place(layer):
            wrap(layer)

    layerwise.restore_layer_on_meta = restore_layer_on_meta
    layerwise.initialize_online_processing = initialize_online_processing
    logger.info("Halo in-place reload of unquantized layers applied")
