"""Give layers quantized online (a bf16 checkpoint served with ``--quantization fp8_*``) vLLM's stock layerwise
lifecycle, which materializes and requantizes their meta-device weights; the image's reload patch skips expert layers
there. Every other layer keeps the patched path."""

import logging

logger = logging.getLogger(__name__)


def _require_stock(patched):
    """vLLM's own function under ``patched``, found through the wrappers' closures; raises when none is."""
    stack, seen = [patched], set()
    while stack:
        fn = stack.pop()
        if id(fn) in seen or not hasattr(fn, "__code__"):
            continue
        seen.add(id(fn))
        if fn.__module__.startswith("vllm."):
            return fn
        stack.extend(cell.cell_contents for cell in fn.__closure__ or ())
    raise RuntimeError(f"no stock {patched.__name__} under the layerwise patches")


def apply() -> None:
    from vllm.model_executor.model_loader.reload import layerwise  # noqa: PLC0415 — vLLM-only lazy import

    restore, wrap = layerwise.restore_layer_on_meta, layerwise.initialize_online_processing
    stock_restore, stock_wrap = _require_stock(restore), _require_stock(wrap)

    def online(layer) -> bool:
        return getattr(getattr(layer, "quant_method", None), "uses_meta_device", False)

    def restore_layer_on_meta(layer, info):
        return (stock_restore if online(layer) else restore)(layer, info)

    def initialize_online_processing(layer):
        return (stock_wrap if online(layer) else wrap)(layer)

    layerwise.restore_layer_on_meta = restore_layer_on_meta
    layerwise.initialize_online_processing = initialize_online_processing
    logger.info("Halo stock layerwise lifecycle for online-quantized layers applied")
