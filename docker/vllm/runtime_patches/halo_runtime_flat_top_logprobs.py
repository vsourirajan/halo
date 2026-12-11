"""Runtime vLLM patch enabling ``return_flat_top_logprobs`` without rebuilding the public Halo vLLM image.

Loaded by ``sitecustomize.py`` after vLLM imports ``chat_completion.protocol`` and ``chat_completion.serving``.
Idempotent: if the image already carries the build-time patch, each hook is a no-op."""

from __future__ import annotations

import base64
import inspect
import sys
from contextvars import ContextVar
from functools import wraps
from typing import Any

import numpy as np
from pydantic.fields import FieldInfo

_PROTOCOL_MOD = "vllm.entrypoints.openai.chat_completion.protocol"
_SERVING_MOD = "vllm.entrypoints.openai.chat_completion.serving"

# Per-request stash while ``chat_completion_full_generator`` runs: (want_flat, requested_k, encoded_per_choice).
_FLAT_STATE: ContextVar[dict[str, Any] | None] = ContextVar("halo_flat_top_logprobs_state", default=None)


def encode_flat_top_logprobs(logprobs: Any, k: int) -> dict[str, Any]:
    """Each position's top ``k`` candidates as base64 little-endian int32 ids and float32 log-probs ``[positions, k]``,
    unused slots -1 / -inf; a ``FlatLogprobs`` position holds the sampled token, then the top k."""
    n = len(logprobs)
    ids = np.full((n, k), -1, dtype="<i4")
    values = np.full((n, k), -np.inf, dtype="<f4")

    flat_cls = None
    try:
        from vllm.logprobs import FlatLogprobs  # noqa: PLC0415 — vLLM-only lazy import

        flat_cls = FlatLogprobs
    except ImportError:
        pass

    is_flat = (flat_cls is not None and isinstance(logprobs, flat_cls)) or (
        hasattr(logprobs, "start_indices")
        and hasattr(logprobs, "end_indices")
        and hasattr(logprobs, "token_ids")
        and hasattr(logprobs, "logprobs")
    )
    if is_flat:
        for i, (start, end) in enumerate(zip(logprobs.start_indices, logprobs.end_indices, strict=True)):
            stop = min(end, start + 1 + k)
            ids[i, : stop - start - 1] = logprobs.token_ids[start + 1 : stop]
            values[i, : stop - start - 1] = logprobs.logprobs[start + 1 : stop]
    else:
        for i, position in enumerate(logprobs):
            ranked = sorted(
                (entry.rank, token_id, entry.logprob)
                for token_id, entry in (position or {}).items()
                if entry.rank is not None and 1 <= entry.rank <= k
            )
            for slot, (_, token_id, logprob) in enumerate(ranked[:k]):
                ids[i, slot], values[i, slot] = token_id, logprob

    return {
        "ids": base64.b64encode(ids.tobytes()).decode("ascii"),
        "logprobs": base64.b64encode(values.tobytes()).decode("ascii"),
        "shape": [n, k],
    }


def _add_pydantic_or_attr_field(
    cls: type, name: str, annotation: Any, default: Any, description: str | None = None
) -> bool:
    """Attach a field to a Pydantic v2 model (rebuilding its schema) or a plain class. Returns True if newly added."""
    if hasattr(cls, "model_fields"):
        if name in cls.model_fields:
            return False
        info = FieldInfo(annotation=annotation, default=default, description=description)
        cls.model_fields[name] = info
        cls.__annotations__ = {**getattr(cls, "__annotations__", {}), name: annotation}
        cls.model_rebuild(force=True)
        return True
    if hasattr(cls, name):
        return False
    setattr(cls, name, default)
    return True


def _patch_protocol(protocol_mod: Any) -> None:
    req_cls = getattr(protocol_mod, "ChatCompletionRequest", None)
    choice_cls = getattr(protocol_mod, "ChatCompletionResponseChoice", None)
    resp_cls = getattr(protocol_mod, "ChatCompletionResponse", None)

    if req_cls is not None:
        added_req = _add_pydantic_or_attr_field(
            req_cls,
            "return_flat_top_logprobs",
            bool,
            False,
            "(halo) Return the top_logprobs candidates as flat base64 arrays on the choice.",
        )
        orig_to_sp = getattr(req_cls, "to_sampling_params", None)
        if added_req and orig_to_sp is not None and not getattr(orig_to_sp, "_halo_flat_wrapped", False):

            @wraps(orig_to_sp)
            def _to_sampling_params(self, *args, **kwargs):
                sampling_params = orig_to_sp(self, *args, **kwargs)
                sampling_params.flat_logprobs = bool(getattr(self, "return_flat_top_logprobs", False))
                return sampling_params

            _to_sampling_params._halo_flat_wrapped = True  # type: ignore[attr-defined]
            req_cls.to_sampling_params = _to_sampling_params

    if choice_cls is not None:
        added_choice = _add_pydantic_or_attr_field(choice_cls, "flat_top_logprobs", dict | None, None)
        if added_choice and resp_cls is not None and hasattr(resp_cls, "model_rebuild"):
            resp_cls.model_rebuild(force=True)


def _patch_serving(serving_mod: Any) -> None:
    serving_cls = getattr(serving_mod, "OpenAIServingChat", None)
    if serving_cls is None or hasattr(serving_cls, "_halo_flat_top_logprobs"):
        return

    serving_cls._halo_flat_top_logprobs = lambda self, logprobs, k: encode_flat_top_logprobs(logprobs, k)

    orig_create = getattr(serving_cls, "_create_chat_logprobs", None)
    if orig_create is not None and not getattr(orig_create, "_halo_flat_wrapped", False):
        sig = inspect.signature(orig_create)

        @wraps(orig_create)
        def _create_chat_logprobs(self, *args, **kwargs):
            state = _FLAT_STATE.get()
            if state is not None and state["want_flat"]:
                bound = sig.bind_partial(self, *args, **kwargs)
                top_logprobs = bound.arguments.get("top_logprobs")
                k = state["k"]
                if top_logprobs is not None and k:
                    state["encoded"].append(self._halo_flat_top_logprobs(top_logprobs, k))
                else:
                    state["encoded"].append(None)
                if "num_output_top_logprobs" in bound.arguments:
                    bound.arguments["num_output_top_logprobs"] = 0
                    return orig_create(*bound.args, **bound.kwargs)
                kwargs["num_output_top_logprobs"] = 0
            return orig_create(self, *args, **kwargs)

        _create_chat_logprobs._halo_flat_wrapped = True  # type: ignore[attr-defined]
        serving_cls._create_chat_logprobs = _create_chat_logprobs

    orig_full = getattr(serving_cls, "chat_completion_full_generator", None)
    if orig_full is not None and not getattr(orig_full, "_halo_flat_wrapped", False):
        full_sig = inspect.signature(orig_full)

        @wraps(orig_full)
        async def _chat_completion_full_generator(self, *args, **kwargs):
            bound = full_sig.bind_partial(self, *args, **kwargs)
            request = bound.arguments.get("request")
            want_flat = bool(
                request is not None
                and getattr(request, "return_flat_top_logprobs", False)
                and getattr(request, "logprobs", False)
                and getattr(request, "top_logprobs", None)
            )
            state = {"want_flat": want_flat, "k": int(request.top_logprobs) if want_flat else 0, "encoded": []}
            token = _FLAT_STATE.set(state)
            try:
                response = await orig_full(self, *args, **kwargs)
            finally:
                _FLAT_STATE.reset(token)

            if want_flat and hasattr(response, "choices") and state["encoded"]:
                for choice, flat in zip(response.choices, state["encoded"], strict=False):
                    if getattr(choice, "flat_top_logprobs", None) is None:
                        choice.flat_top_logprobs = flat
            return response

        _chat_completion_full_generator._halo_flat_wrapped = True  # type: ignore[attr-defined]
        serving_cls.chat_completion_full_generator = _chat_completion_full_generator


def apply() -> None:
    """Idempotently patch whichever of vLLM's chat protocol/serving modules are imported."""
    protocol_mod = sys.modules.get(_PROTOCOL_MOD)
    if protocol_mod is not None:
        _patch_protocol(protocol_mod)
    serving_mod = sys.modules.get(_SERVING_MOD)
    if serving_mod is not None:
        _patch_serving(serving_mod)
