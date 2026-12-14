"""Benchmark only: every chat request generates to its max_tokens, so a rollout-length sweep fixes the generated
length. Put this directory first on the vLLM server's PYTHONPATH: it runs the next sitecustomize on the path (Halo's
runtime patches, or the image's own), then patches chat requests once vLLM imports their protocol module."""

import importlib.abc
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGET = "vllm.entrypoints.openai.chat_completion.protocol"


def _run_next_sitecustomize():
    own = [entry for entry in sys.path if os.path.abspath(entry or os.curdir) == _HERE]
    for entry in own:
        sys.path.remove(entry)
    try:
        for entry in sys.path:
            path = os.path.join(os.path.abspath(entry or os.curdir), "sitecustomize.py")
            if os.path.isfile(path):
                spec = importlib.util.spec_from_file_location("_next_sitecustomize", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    finally:
        sys.path[:0] = own
    return None


def _force_ignore_eos(protocol) -> None:
    original = protocol.ChatCompletionRequest.to_sampling_params

    def to_sampling_params(self, *args, **kwargs):
        self.ignore_eos = True
        return original(self, *args, **kwargs)

    protocol.ChatCompletionRequest.to_sampling_params = to_sampling_params


class _AfterImport(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._resolving = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET or self._resolving:
            return None
        self._resolving = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._resolving = False
        if spec is None or spec.loader is None:
            return None
        original_exec_module = spec.loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            sys.meta_path.remove(self)
            _force_ignore_eos(module)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_next = _run_next_sitecustomize()
# The image's identity patch names the served patches from ``sitecustomize._PATCHES``, which is now this module.
_PATCHES = getattr(_next, "_PATCHES", {})
sys.meta_path.insert(0, _AfterImport())
