"""Load a fused ``[E, N, K]`` expert bank in one weight-loader call when every expert is local, unbiased and held
full-precision (unquantized, or quantized online after the load), through the loader's 3-D full-load path, which
narrows each TP rank's slice as the per-expert load does.
Stock ``RoutedExperts.load_weights`` unbinds the bank and calls the loader once per expert; vLLM posts a weight
update's next receive only once ``load_weights`` returned, so those calls paced the sync.

Applied by recompiling the method from its own source with the one branch added; a vLLM whose source differs keeps
the stock method and logs why."""

import inspect
import logging
import textwrap

logger = logging.getLogger(__name__)

_PER_EXPERT = """            # Unified loading logic for fused and non-fused experts
            loaded_experts = experts_shard.unbind()"""
_WHOLE_BANK = """            if (
                is_fused
                and (self.quant_config is None or getattr(self.quant_method, "uses_meta_device", False))
                and self.expert_map_manager.expert_map is None
                and self.expert_map_manager.num_fused_shared_experts == 0
                and "bias" not in weight_name
                and experts_shard.shape[0] == param.shape[0]
            ):
                if param.weight_loader(
                    param=param,
                    loaded_weight=experts_shard,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=0,
                    return_success=True,
                ):
                    yield param_name
                continue
"""


def apply() -> None:
    from vllm.model_executor.layers.fused_moe import routed_experts  # noqa: PLC0415 — vLLM-only lazy import

    source = textwrap.dedent(inspect.getsource(routed_experts.RoutedExperts.load_weights))
    if source.count(_PER_EXPERT) != 1:
        logger.warning("Halo whole-bank expert load not applied: RoutedExperts.load_weights changed upstream")
        return
    namespace: dict = {}
    exec(
        compile(source.replace(_PER_EXPERT, _WHOLE_BANK + _PER_EXPERT), routed_experts.__file__, "exec"),
        routed_experts.__dict__,
        namespace,
    )
    routed_experts.RoutedExperts.load_weights = namespace["load_weights"]
    logger.info("Halo whole-bank fused expert load applied")
