"""Halo's runtime patches on the prebuilt vLLM image, which need no rebuild: mount this directory and put it first on
``PYTHONPATH`` (``docker-compose.vllm.yml`` does both). Python imports only the first ``sitecustomize`` on the path, so
this one runs the image's own first, then applies each patch below right after vLLM executes its target module.

vLLM must not be imported here (it would pull torch in during ``site``), hence the import hook."""

import importlib
import importlib.abc
import importlib.util
import logging
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# vLLM module -> the patch modules applied, in order, once it executed.
_RUNTIME_PATCHES = {
    "vllm.model_executor.layers.fused_moe.routed_experts": ("halo_runtime_whole_bank_load",),
    "vllm.model_executor.models.utils": ("halo_runtime_tie_scan_memo",),
    "vllm.model_executor.model_loader.reload.layerwise": (
        "halo_runtime_layerwise_in_place",
        "halo_runtime_online_quant_reload",
    ),
    "vllm.model_executor.layers.quantization.online.fp8": ("halo_runtime_online_fp8_batched",),
    "vllm.distributed.weight_transfer.nccl_engine": ("halo_runtime_delta_sync",),
    "vllm.v1.worker.gpu.sample.logprob": ("halo_runtime_split_logprobs",),
}


def _run_image_sitecustomize():
    for entry in sys.path:
        path = os.path.join(os.path.abspath(entry or os.curdir), "sitecustomize.py")
        if os.path.dirname(path) != _HERE and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_image_sitecustomize", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    return None


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """Wraps the target's loader so the patch runs after the module, and after any patch the image's hook applies."""

    def __init__(self, patches: dict[str, tuple[str, ...]]):
        self._pending = dict(patches)
        self._resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        patch_names = self._pending.get(fullname)
        if patch_names is None or fullname in self._resolving:
            return None
        self._resolving.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._resolving.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        original_exec_module = spec.loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            self._pending.pop(fullname, None)
            for patch_name in patch_names:
                try:
                    importlib.import_module(patch_name).apply()
                except Exception:  # noqa: BLE001 — a broken patch must not break vLLM's own import
                    logging.getLogger(__name__).exception("failed to apply Halo runtime patch %s", patch_name)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_image = _run_image_sitecustomize()
# The image's identity patch names every served patch from ``sitecustomize._PATCHES``, which is this module.
_PATCHES = {
    **getattr(_image, "_PATCHES", {}),
    **{f"{target}#{name}": name for target, names in _RUNTIME_PATCHES.items() for name in names},
}
sys.meta_path.insert(0, _PatchAfterImport(_RUNTIME_PATCHES))
