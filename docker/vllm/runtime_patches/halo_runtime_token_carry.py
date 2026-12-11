"""Runtime vLLM patch for token-in-token-out multi-turn rollouts: a chat request naming ``halo_prefix_token_ids`` (the
previous turn's prompt ids followed by the ids it sampled) is prompted with those exact ids, followed by the chat
template's render of only what the conversation appended since (tool results, the generation prompt).

Beside the request's own render, the template renders the conversation up to the last assistant message as text only,
untokenized; the splice keeps the template's text from that render's last stop token on, tokenized alone, after the
model's own ids. The first turn's prompt, which the ids must open with, is cached per conversation opening. A request
whose renders disagree, or whose ids do not open like the conversation, keeps the template render and is counted.
Loaded by ``sitecustomize.py`` without rebuilding the image."""

from __future__ import annotations

import collections
import contextvars
import dataclasses
import hashlib
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

from pydantic.fields import FieldInfo

logger = logging.getLogger(__name__)

PREFIX_FIELD = "halo_prefix_token_ids"
TALLY_EVERY = 200
OPENING_CACHE_SIZE = 4096
FALLBACK_WARNINGS_PER_OUTCOME = 5

_PROTOCOL_MOD = "vllm.entrypoints.openai.chat_completion.protocol"
_RENDERER_MOD = "vllm.renderers.online_renderer"
_HF_RENDERER_MOD = "vllm.renderers.hf"

outcomes: collections.Counter[str] = collections.Counter()
extra_render_seconds = 0.0
opening_cache: collections.OrderedDict[str, list[int]] = collections.OrderedDict()


class _CarryRender:
    """What the HF renderer leaves for the splice when it renders a carried request's conversation."""

    def __init__(self, messages: list[Any], first_assistant: int, last_assistant: int) -> None:
        self.messages = messages
        self.first_assistant = first_assistant
        self.last_assistant = last_assistant
        self.full_text: str | None = None
        self.closed_text: str | None = None
        self.opening_ids: list[int] | None = None
        self.failure: str | None = None
        self.extra_seconds = 0.0


_carry_render: contextvars.ContextVar[_CarryRender | None] = contextvars.ContextVar("halo_carry_render", default=None)


def splice_prompt(
    model_prefix: Sequence[int],
    template_opening: Sequence[int],
    closed_text: str,
    full_text: str,
    full_ids: Sequence[int],
    stop_ids: frozenset[int],
    stop_texts: Sequence[str],
    encode: Callable[[str], list[int]],
) -> tuple[list[int] | None, str]:
    """``(prompt, "spliced")``, or ``(None, reason)`` where the splice would not be the conversation the template
    renders: ``template_opening`` is the first turn's prompt ids, ``closed_text`` the render through the last assistant
    message without a generation prompt, ``full_text``/``full_ids`` the request's own render. The model's closing stop
    token gives way to the template's, which the template's tail follows; the tail is tokenized alone, so it must
    equal the end of ``full_ids``."""
    if not model_prefix:
        return None, "empty prefix"
    if len(model_prefix) <= len(template_opening) or list(model_prefix[: len(template_opening)]) != list(
        template_opening
    ):
        return None, "prefix ids do not open like this conversation's render"
    if len(full_text) <= len(closed_text) or not full_text.startswith(closed_text):
        return None, "template render not prefix-stable at the last assistant turn"
    matches = [(pos, len(text)) for text in stop_texts if (pos := closed_text.rfind(text)) >= 0]
    if not matches:
        return None, "no stop token in the template prefix"
    cut, stop_len = max(matches, key=lambda match: (match[0] + match[1], -match[0]))
    if closed_text[cut + stop_len :].strip():
        return None, "stop token does not close the template prefix"
    tail = encode(full_text[cut:])
    if not tail or len(tail) > len(full_ids) or list(full_ids[len(full_ids) - len(tail) :]) != tail:
        return None, "template tail does not tokenize alone"
    keep = len(model_prefix) - (1 if model_prefix[-1] in stop_ids else 0)
    return list(model_prefix[:keep]) + tail, "spliced"


def _role(message: Any) -> str | None:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def _record(outcome: str, seconds: float = 0.0) -> None:
    global extra_render_seconds
    outcomes[outcome] += 1
    extra_render_seconds += seconds
    if outcome != "spliced" and outcomes[outcome] <= FALLBACK_WARNINGS_PER_OUTCOME:
        logger.warning("token carry fell back to the template render: %s", outcome)
    total = sum(outcomes.values())
    if total % TALLY_EVERY == 0:
        logger.warning(
            "token carry tally: %d carried requests, outcomes %s, extra render %.1f ms/request, opening cache %d",
            total,
            dict(outcomes),
            extra_render_seconds / total * 1e3,
            len(opening_cache),
        )


def _stops(renderer_self: Any) -> tuple[frozenset[int], tuple[str, ...]]:
    cached = getattr(renderer_self, "_halo_token_carry_stops", None)
    if cached is not None:
        return cached
    tokenizer = renderer_self.renderer.get_tokenizer()
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    generation = renderer_self.model_config.try_get_generation_config() or {}
    configured = generation.get("eos_token_id")
    if configured is not None:
        ids.update(int(x) for x in (configured if isinstance(configured, (list, tuple)) else [configured]))
    texts = tuple(text for text in tokenizer.convert_ids_to_tokens(sorted(ids)) if text)
    renderer_self._halo_token_carry_stops = (frozenset(ids), texts)
    return renderer_self._halo_token_carry_stops


def _encoder(renderer_self: Any) -> Callable[[str], list[int]]:
    tokenizer = renderer_self.renderer.get_tokenizer()
    return lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _opening_key(messages: Sequence[Any], params: Any) -> str:
    payload = [list(messages), params.chat_template, params.chat_template_kwargs]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _with_generation_prompt(params: Any, add_generation_prompt: bool) -> Any:
    kwargs = {**params.chat_template_kwargs, "add_generation_prompt": add_generation_prompt}
    return dataclasses.replace(params, chat_template_kwargs={**kwargs, "continue_final_message": False})


def _add_request_field(req_cls: type) -> None:
    if PREFIX_FIELD in getattr(req_cls, "model_fields", {}):
        return
    req_cls.model_fields[PREFIX_FIELD] = FieldInfo(
        annotation=list[int] | None,
        default=None,
        description="(halo) The previous turn's prompt ids and sampled ids, which this request's prompt continues.",
    )
    req_cls.__annotations__ = {**getattr(req_cls, "__annotations__", {}), PREFIX_FIELD: list[int] | None}
    req_cls.model_rebuild(force=True)


def _wrap_render_messages(renderer_cls: type) -> None:
    original = renderer_cls.render_messages_async
    if getattr(original, "_halo_token_carry", False):
        return

    @wraps(original)
    async def render_messages_async(self, messages, params):
        rendered = await original(self, messages, params)
        job = _carry_render.get()
        if job is None or messages is not job.messages or job.full_text is not None:
            return rendered
        job.full_text = rendered[1].get("prompt")
        start = time.perf_counter()
        try:
            _, closed = await original(
                self, messages[: job.last_assistant + 1], _with_generation_prompt(params, False)
            )
            job.closed_text = closed.get("prompt")
            opening_messages = messages[: job.first_assistant]
            key = _opening_key(opening_messages, params)
            job.opening_ids = opening_cache.get(key)
            if job.opening_ids is None:
                _, opening = await original(self, opening_messages, _with_generation_prompt(params, True))
                tokenizer = self.get_tokenizer()
                job.opening_ids = list(tokenizer(opening.get("prompt") or "", add_special_tokens=False)["input_ids"])
                opening_cache[key] = job.opening_ids
                if len(opening_cache) > OPENING_CACHE_SIZE:
                    opening_cache.popitem(last=False)
            else:
                opening_cache.move_to_end(key)
        except TimeoutError:
            job.failure = "carry render timed out"
        job.extra_seconds = time.perf_counter() - start
        return rendered

    render_messages_async._halo_token_carry = True  # type: ignore[attr-defined]
    renderer_cls.render_messages_async = render_messages_async


def _wrap_preprocess_chat(renderer_cls: type) -> None:
    original = renderer_cls.preprocess_chat
    if getattr(original, "_halo_token_carry", False):
        return

    @wraps(original)
    async def preprocess_chat(self, request, messages, *args, **kwargs):
        prefix = getattr(request, PREFIX_FIELD, None)
        if not prefix:
            return await original(self, request, messages, *args, **kwargs)
        assistant = [i for i, message in enumerate(messages) if _role(message) == "assistant"]
        if not assistant:
            _record("no assistant turn to continue")
            return await original(self, request, messages, *args, **kwargs)
        job = _CarryRender(messages, assistant[0], assistant[-1])
        token = _carry_render.set(job)
        try:
            conversation, engine_inputs = await original(self, request, messages, *args, **kwargs)
        except TimeoutError:
            _record("request render timed out")
            raise
        finally:
            _carry_render.reset(token)
        seconds = job.extra_seconds
        if job.failure is not None or job.closed_text is None or job.full_text is None or job.opening_ids is None:
            _record(job.failure or "renderer did not render the carry", seconds)
            return conversation, engine_inputs
        if len(engine_inputs) != 1 or "prompt_token_ids" not in engine_inputs[0]:
            _record("unexpected engine input shape", seconds)
            return conversation, engine_inputs
        stop_ids, stop_texts = _stops(self)
        spliced, outcome = splice_prompt(
            prefix,
            job.opening_ids,
            job.closed_text,
            job.full_text,
            engine_inputs[0]["prompt_token_ids"],
            stop_ids,
            stop_texts,
            _encoder(self),
        )
        _record(outcome, seconds)
        if spliced is not None:
            self.renderer.validate_token_ids(spliced, parameter=PREFIX_FIELD)
            engine_inputs[0]["prompt_token_ids"] = spliced
            engine_inputs[0].pop("prompt", None)
        return conversation, engine_inputs

    preprocess_chat._halo_token_carry = True  # type: ignore[attr-defined]
    renderer_cls.preprocess_chat = preprocess_chat


def apply() -> None:
    """Idempotent: the request field once its protocol module ran, each render wrap once its renderer's did."""
    if (mod := sys.modules.get(_PROTOCOL_MOD)) is not None and hasattr(mod, "ChatCompletionRequest"):
        _add_request_field(mod.ChatCompletionRequest)
    if (mod := sys.modules.get(_RENDERER_MOD)) is not None and hasattr(mod, "OnlineRenderer"):
        _wrap_preprocess_chat(mod.OnlineRenderer)
    if (mod := sys.modules.get(_HF_RENDERER_MOD)) is not None and hasattr(mod, "HfRenderer"):
        _wrap_render_messages(mod.HfRenderer)
