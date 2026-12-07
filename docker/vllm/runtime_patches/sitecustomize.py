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

# vLLM module -> runtime patch module(s) applied once it executed.
_RUNTIME_PATCHES: dict[str, tuple[str, ...]] = {
    "vllm.model_executor.layers.fused_moe.routed_experts": ("halo_runtime_whole_bank_load",),
    "vllm.model_executor.models.utils": ("halo_runtime_tie_scan_memo",),
    "vllm.model_executor.model_loader.reload.layerwise": ("halo_runtime_layerwise_in_place",),
    "vllm.entrypoints.openai.chat_completion.protocol": (
        "halo_runtime_flat_top_logprobs",
        "halo_runtime_sampler_replay",
    ),
    "vllm.entrypoints.openai.chat_completion.serving": (
        "halo_runtime_flat_top_logprobs",
        "halo_runtime_sampler_replay",
    ),
    "vllm.v1.worker.gpu.model_runner": ("halo_runtime_sampler_replay",),
    "vllm.v1.worker.gpu_model_runner": ("halo_runtime_sampler_replay",),
    "vllm.v1.worker.gpu_worker": ("halo_runtime_sampler_replay",),
}


def _run_image_sitecustomize() -> dict[str, str]:
    for entry in sys.path:
        path = os.path.join(os.path.abspath(entry or os.curdir), "sitecustomize.py")
        if os.path.dirname(path) != _HERE and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_image_sitecustomize", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            raw = getattr(mod, "_PATCHES", None)
            if isinstance(raw, dict):
                return {
                    str(k): (v if isinstance(v, str) else ",".join(str(x) for x in v))
                    for k, v in raw.items()
                }
            return {}
    return {}


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    """Wraps the target's loader so the patch runs after the module, and after any patch the image's hook applies."""

    def __init__(self, patches: dict[str, str | tuple[str, ...]]):
        self._pending = dict(patches)
        self._resolving: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        patch_entry = self._pending.get(fullname)
        if patch_entry is None or fullname in self._resolving:
            return None
        patch_names = (patch_entry,) if isinstance(patch_entry, str) else patch_entry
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


_IMAGE_PATCHES = _run_image_sitecustomize()

# The stock vLLM image's ``vllm_image_identity_patch.py`` executes:
#     ",".join(sorted(sys.modules["sitecustomize"]._PATCHES.values()))
# Keep every value in ``_PATCHES`` a plain ``str`` (never a tuple) so the prebuilt image's identity patch succeeds
# without raising TypeError and reports both baked-in image patches and runtime overlay patches on ``/server_info``.
_PATCHES: dict[str, str] = {
    **_IMAGE_PATCHES,
    **{
        target: ",".join(([_IMAGE_PATCHES[target]] if target in _IMAGE_PATCHES else []) + list(names))
        for target, names in _RUNTIME_PATCHES.items()
    },
}

sys.meta_path.insert(0, _PatchAfterImport(_RUNTIME_PATCHES))
