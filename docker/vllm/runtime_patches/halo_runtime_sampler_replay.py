"""Runtime vLLM patch capturing Sampler Replay states (arXiv:2611.41862) into sparse node-local BF16 files.

Activated only when ``HALO_VLLM_SAMPLER_REPLAY`` names a non-empty subset of ``layers,final,logits``.
Loaded by ``sitecustomize.py`` without rebuilding the public Halo vLLM image; supports Model Runner V2 and V1."""

from __future__ import annotations

import atexit
import ctypes
import inspect
import logging
import math
import os
import platform
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import wraps
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

VALID_FIELDS = ("layers", "final", "logits")
ENV_VAR = "HALO_VLLM_SAMPLER_REPLAY"

SLOTS = 5
WRITERS = 4
COPY_BYTES = 64 << 20

_PROTOCOL_MOD = "vllm.entrypoints.openai.chat_completion.protocol"
_SERVING_MOD = "vllm.entrypoints.openai.chat_completion.serving"
_V2_RUNNER_MOD = "vllm.v1.worker.gpu.model_runner"
_V1_RUNNER_MOD = "vllm.v1.worker.gpu_model_runner"
_WORKER_MOD = "vllm.v1.worker.gpu_worker"

_active_rings: list[SamplerReplayRing] = []


def configured_fields() -> tuple[str, ...]:
    """Parsed fields from ``HALO_VLLM_SAMPLER_REPLAY`` in canonical order, or ``()`` when unset."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return ()
    requested = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in requested if name not in VALID_FIELDS]
    if unknown:
        raise ValueError(f"{ENV_VAR}={raw!r} names unknown field(s) {unknown}; expected a subset of {VALID_FIELDS}")
    return tuple(name for name in VALID_FIELDS if name in requested)


def _interleave_numa() -> None:
    """Best-effort MPOL_INTERLEAVE on x86_64 Linux so large replay staging/tmpfs pages spread across NUMA nodes."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return
    try:
        every_node = ctypes.c_ulong(2**64 - 1)
        # syscall 238 = set_mempolicy, mode 3 = MPOL_INTERLEAVE
        status = ctypes.CDLL(None).syscall(
            ctypes.c_long(238), ctypes.c_long(3), ctypes.byref(every_node), ctypes.c_ulong(64)
        )
        if status != 0:
            logger.warning("sampler_replay: set_mempolicy(MPOL_INTERLEAVE) returned %d", status)
    except Exception:  # noqa: BLE001 — restricted container seccomp must not fail server boot
        logger.warning("sampler_replay: could not set MPOL_INTERLEAVE", exc_info=True)


def _as_int16_numpy(tensor: torch.Tensor) -> np.ndarray:
    """View a CPU BF16 tensor as int16 numpy bytes for ``os.pwritev`` (numpy has no bfloat16)."""
    return tensor.view(torch.int16).numpy()


def _move_pwritev(fd: int, buffers: list[np.ndarray], offset: int) -> None:
    """Write ``buffers`` contiguously at ``offset``, chunking at 1024 iovecs and resuming partial writes."""
    views = [memoryview(buf).cast("B") for buf in buffers if buf.nbytes]
    idx = 0
    while idx < len(views):
        written = os.pwritev(fd, views[idx : idx + 1024], offset)
        if written <= 0:
            raise OSError(f"sampler_replay: os.pwritev wrote {written} bytes at offset {offset}")
        offset += written
        while idx < len(views) and written >= len(views[idx]):
            written -= len(views[idx])
            idx += 1
        if written:
            views[idx] = views[idx][written:]


def _uses_disk_pool(key: str) -> bool:
    """Files outside ``/dev/shm`` reuse hard-linked pool files to avoid filesystem allocation slowdowns."""
    return not os.path.abspath(key).startswith("/dev/shm/")


def _link_pool(key: str, fields: tuple[str, ...]) -> None:
    """Hard-link ``<key>.<field>`` to an unlinked pool file beside the run directory."""
    parent = os.path.dirname(os.path.abspath(key))
    pool = f"{parent}.pool/{os.getpid()}"
    os.makedirs(pool, exist_ok=True)
    first = fields[0]
    i = 0
    while os.path.exists(f"{pool}/{i}.{first}") and os.stat(f"{pool}/{i}.{first}").st_nlink > 1:
        i += 1
    for field in fields:
        pool_path = f"{pool}/{i}.{field}"
        os.close(os.open(pool_path, os.O_WRONLY | os.O_CREAT, 0o644))
        os.link(pool_path, f"{key}.{field}")


class SamplerReplayRing:
    """Double-buffered GPU ring + pinned host slots + background ``pwritev`` writers for async vLLM serving.

    Finished requests are flushed and their file descriptors closed before ``finish_requests`` returns, so the
    trainer can immediately read every byte as soon as the HTTP response arrives."""

    def __init__(
        self,
        fields: tuple[str, ...],
        *,
        layer_capacity: int,
        sample_capacity: int,
        max_len: int,
        num_layers: int,
        hidden_size: int,
        vocab_size: int,
        device: torch.device,
    ):
        self.fields = fields
        self.layer_capacity = layer_capacity
        self.sample_capacity = sample_capacity
        self.max_len = max_len
        self.device = device
        trailing = {
            "layers": (num_layers + 1, hidden_size),
            "final": (hidden_size,),
            "logits": (vocab_size,),
        }
        shapes = {f: (layer_capacity if f == "layers" else sample_capacity, *trailing[f]) for f in fields}
        cuda = device.type == "cuda"
        self.row_bytes = {f: 2 * math.prod(trailing[f]) for f in fields}
        self.gpu = {f: torch.empty((2, *shapes[f]), dtype=torch.bfloat16, device=device) for f in fields}
        self.pinned = {
            f: [torch.empty(shapes[f], dtype=torch.bfloat16, pin_memory=cuda) for _ in range(SLOTS)] for f in fields
        }
        self.host = {f: [_as_int16_numpy(t) for t in self.pinned[f]] for f in fields}
        self.free: list[int] = list(range(SLOTS))
        self.pending: deque[tuple[Any, int, set[int]]] = deque()
        self.writers: ThreadPoolExecutor | None = None
        self.stream = torch.cuda.Stream(device, priority=-1) if cuda else None

        self._next_req_num = 0
        self.req_index: dict[str, int] = {}
        self.req_fds: dict[int, dict[str, int]] = {}
        self.next_position: dict[int, int] = {}
        self.req_stop_info: dict[int, tuple[int | None, set[int], int]] = {}
        self.half = 0
        self.layer_rows = 0
        self.sample_rows = 0
        self.layer_tables: list[np.ndarray] = []
        self.sample_tables: list[np.ndarray] = []
        self.half_req_nums: set[int] = set()
        self.copy_events: list[Any] = [None, None]

    def register_request(
        self,
        req_id: str,
        extra_args: dict[str, Any] | None,
        *,
        max_tokens: int | None = None,
        stop_token_ids: set[int] | None = None,
    ) -> int:
        """Register ``req_id`` if it carries ``sampler_replay_key``, else mark ``-1`` (unrecorded)."""
        args = extra_args or {}
        key = args.get("sampler_replay_key")
        if not key:
            self.req_index[req_id] = -1
            return -1
        os.makedirs(os.path.dirname(os.path.abspath(key)), exist_ok=True)
        if _uses_disk_pool(key) and not os.path.exists(f"{key}.{self.fields[0]}"):
            _link_pool(key, self.fields)
        fds = {f: os.open(f"{key}.{f}", os.O_WRONLY | os.O_CREAT, 0o644) for f in self.fields}
        for f, fd in fds.items():
            os.ftruncate(fd, self.max_len * self.row_bytes[f])
        num = self._next_req_num
        self._next_req_num += 1
        self.req_index[req_id] = num
        self.req_fds[num] = fds
        self.next_position[num] = int(args.get("sampler_replay_from", 0))
        self.req_stop_info[num] = (max_tokens, set(stop_token_ids or ()), 0)
        return num

    def capture_step(
        self,
        req_ids: list[str],
        starts: np.ndarray,
        counts: np.ndarray,
        *,
        layers: list[torch.Tensor] | torch.Tensor | None = None,
        final: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        discard_mask: np.ndarray | None = None,
        extra_args_by_req: dict[str, dict[str, Any] | None] | None = None,
        stop_info_by_req: dict[str, tuple[int | None, set[int]]] | None = None,
        flush_async: bool = False,
    ) -> None:
        """Stage newly computed positions for recorded requests in one step; flush first if the active half fills."""
        num_reqs = len(req_ids)
        if num_reqs == 0:
            return
        extra_map = extra_args_by_req or {}
        stop_map = stop_info_by_req or {}
        numbers = np.array(
            [
                self.req_index[r]
                if r in self.req_index
                else self.register_request(
                    r,
                    extra_map.get(r),
                    max_tokens=stop_map[r][0] if r in stop_map else None,
                    stop_token_ids=stop_map[r][1] if r in stop_map else None,
                )
                for r in req_ids
            ],
            dtype=np.int64,
        )
        kept = np.flatnonzero(numbers >= 0)
        if not len(kept):
            return

        starts = np.asarray(starts, dtype=np.int64)[:num_reqs]
        counts = np.asarray(counts, dtype=np.int64)[:num_reqs]
        bounds = np.concatenate(([0], np.cumsum(counts)))
        total_tokens = int(bounds[-1])

        recorded = np.array([self.next_position[int(numbers[i])] for i in kept], dtype=np.int64)
        gap = np.flatnonzero(starts[kept] > recorded)
        if len(gap):
            bad = kept[gap[0]]
            raise RuntimeError(
                f"sampler_replay: request {req_ids[bad]} computes from position {starts[bad]} past recorded "
                f"{recorded[gap[0]]} — disable prefix caching (--no-enable-prefix-caching)."
            )
        skip = np.minimum(recorded - starts[kept], counts[kept])
        new_mask = skip < counts[kept]
        new_next = np.maximum(recorded, starts[kept] + counts[kept])
        for idx, val in zip(kept, new_next, strict=True):
            self.next_position[int(numbers[idx])] = int(val)

        need_layers = "layers" in self.fields
        need_sample = "final" in self.fields or "logits" in self.fields
        if (need_layers and self.layer_rows + total_tokens > self.layer_capacity) or (
            need_sample and self.sample_rows + num_reqs > self.sample_capacity
        ):
            self._flush()

        half, layer_row, sample_row = self.half, self.layer_rows, self.sample_rows
        if need_layers:
            if layers is None:
                raise RuntimeError("sampler_replay: 'layers' capture enabled but no layer hidden states were captured")
            if isinstance(layers, torch.Tensor):
                self.gpu["layers"][half, layer_row : layer_row + total_tokens].copy_(
                    layers[:total_tokens].to(torch.bfloat16)
                )
            else:
                torch.stack(
                    [t[:total_tokens].to(torch.bfloat16) for t in layers],
                    dim=1,
                    out=self.gpu["layers"][half, layer_row : layer_row + total_tokens],
                )
        if "final" in self.fields:
            if final is None:
                raise RuntimeError("sampler_replay: 'final' capture enabled but no final hidden states were captured")
            self.gpu["final"][half, sample_row : sample_row + num_reqs].copy_(final[:num_reqs].to(torch.bfloat16))
        if "logits" in self.fields:
            if logits is None:
                raise RuntimeError("sampler_replay: 'logits' capture enabled but no logits were captured")
            self.gpu["logits"][half, sample_row : sample_row + num_reqs].copy_(logits[:num_reqs].to(torch.bfloat16))

        discard = (
            np.zeros(num_reqs, dtype=bool)
            if discard_mask is None
            else np.asarray(discard_mask, dtype=bool)[:num_reqs]
        )
        sampled = kept[new_mask & ~discard[kept]]
        if new_mask.any():
            lt = np.stack(
                [numbers[kept], starts[kept] + skip, counts[kept] - skip, layer_row + bounds[kept] + skip], axis=1
            )[new_mask]
            self.layer_tables.append(lt)
            self.half_req_nums.update(int(n) for n in lt[:, 0])
        if len(sampled):
            st = np.stack(
                [numbers[sampled], starts[sampled] + counts[sampled] - 1, np.ones_like(sampled), sample_row + sampled],
                axis=1,
            )
            self.sample_tables.append(st)
            self.half_req_nums.update(int(n) for n in st[:, 0])

        self.layer_rows = layer_row + (total_tokens if need_layers else 0)
        self.sample_rows = sample_row + (num_reqs if need_sample else 0)
        if flush_async and self.half_req_nums:
            self._flush()

    def wait_requests(self, req_ids: list[str] | set[str]) -> None:
        """Flush staged rows and wait for background writes of ``req_ids`` without closing their fds yet."""
        if not req_ids:
            return
        target_nums = {self.req_index[r] for r in req_ids if r in self.req_index and self.req_index[r] >= 0}
        if not target_nums:
            return
        if self.half_req_nums & target_nums:
            self._flush()
        while self.pending and any(reqs & target_nums for _, _, reqs in self.pending):
            future, slot, _ = self.pending.popleft()
            future.result()
            self.free.append(slot)

    def wait_if_sampled_done(self, req_ids: list[str], sampled_token_ids: Any) -> None:
        """After ``sample_tokens``, wait for any request that hit ``max_tokens`` or a stop/EOS token so its bytes
        are written to disk before EngineCore sends ``finished=True`` to the API server."""
        if not req_ids or sampled_token_ids is None:
            return
        finishing: list[str] = []
        for idx, req_id in enumerate(req_ids):
            num = self.req_index.get(req_id, -1)
            if num < 0 or num not in self.req_stop_info:
                continue
            max_tokens, stop_ids, gen_count = self.req_stop_info[num]
            tokens = sampled_token_ids[idx] if idx < len(sampled_token_ids) else ()
            if isinstance(tokens, int):
                tokens = (tokens,)
            elif hasattr(tokens, "tolist"):
                tokens = tokens.tolist()
            if not tokens:
                continue
            gen_count += len(tokens)
            self.req_stop_info[num] = (max_tokens, stop_ids, gen_count)
            hit_stop = bool(stop_ids) and any(int(t) in stop_ids for t in tokens)
            hit_max = max_tokens is not None and gen_count >= max_tokens
            if hit_stop or hit_max:
                finishing.append(req_id)
        if finishing:
            self.wait_requests(finishing)

    def finish_requests(self, finished_req_ids: list[str] | set[str]) -> None:
        """Flush any buffered rows for finished requests, wait for their writes, and close their file descriptors."""
        if not finished_req_ids:
            return
        finished_nums: set[int] = set()
        for req_id in finished_req_ids:
            num = self.req_index.pop(req_id, None)
            if num is not None and num >= 0:
                finished_nums.add(num)
        if not finished_nums:
            return
        if self.half_req_nums & finished_nums:
            self._flush()
        # Drain pending writers until none holds a reference to any finishing request's fd.
        while self.pending and any(reqs & finished_nums for _, _, reqs in self.pending):
            future, slot, _ = self.pending.popleft()
            future.result()
            self.free.append(slot)
        for num in finished_nums:
            fds = self.req_fds.pop(num, None)
            self.next_position.pop(num, None)
            self.req_stop_info.pop(num, None)
            if fds is not None:
                for fd in fds.values():
                    os.close(fd)

    def _flush(self) -> None:
        """Copy the active GPU half to a pinned host slot and submit writing on the background thread pool."""
        if not self.layer_tables and not self.sample_tables:
            return
        if not self.free:
            future, slot, _ = self.pending.popleft()
            future.result()
            self.free.append(slot)
        slot = self.free.pop()
        half = self.half
        layer_rows, sample_rows, stream = self.layer_rows, self.sample_rows, self.stream
        event = None
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            for field, gpu_buf in self.gpu.items():
                rows = layer_rows if field == "layers" else sample_rows
                if rows == 0:
                    continue
                piece = max(1, COPY_BYTES // self.row_bytes[field])
                for start in range(0, rows, piece):
                    end = min(rows, start + piece)
                    self.pinned[field][slot][start:end].copy_(gpu_buf[half, start:end], non_blocking=True)
            if stream is not None:
                event = torch.cuda.Event(blocking=True)
                event.record(stream)
        if self.writers is None:
            cuda = stream is not None
            self.writers = ThreadPoolExecutor(
                WRITERS,
                initializer=torch.cuda.set_device if cuda else None,
                initargs=(self.device,) if cuda else (),
            )
        layer_table = np.concatenate(self.layer_tables) if self.layer_tables else np.zeros((0, 4), dtype=np.int64)
        sample_table = np.concatenate(self.sample_tables) if self.sample_tables else np.zeros((0, 4), dtype=np.int64)
        touched = set(self.half_req_nums)
        fds_snapshot = {num: self.req_fds[num] for num in touched if num in self.req_fds}
        future = self.writers.submit(self._write_slot, slot, event, layer_table, sample_table, fds_snapshot)
        self.pending.append((future, slot, touched))
        self.copy_events[half] = event
        self.half = 1 - half
        self.layer_rows = 0
        self.sample_rows = 0
        self.layer_tables = []
        self.sample_tables = []
        self.half_req_nums = set()
        if self.copy_events[self.half] is not None:
            torch.cuda.current_stream().wait_event(self.copy_events[self.half])

    def _write_slot(
        self,
        slot: int,
        event: Any,
        layer_table: np.ndarray,
        sample_table: np.ndarray,
        fds_snapshot: dict[int, dict[str, int]],
    ) -> None:
        if event is not None:
            event.synchronize()
        for field in self.fields:
            table = layer_table if field == "layers" else sample_table
            if not len(table):
                continue
            host, size = self.host[field][slot], self.row_bytes[field]
            order = np.lexsort((table[:, 1], table[:, 0]))
            table = table[order]
            splits = np.flatnonzero(np.diff(table[:, 0])) + 1
            for req_rows in np.split(table, splits):
                if not len(req_rows):
                    continue
                if len(req_rows) > 1 and not (req_rows[1:, 1] == req_rows[:-1, 1] + req_rows[:-1, 2]).all():
                    raise RuntimeError(f"sampler_replay: non-contiguous positions for request {req_rows[0, 0]}")
                req_num = int(req_rows[0, 0])
                fd = fds_snapshot[req_num][field]
                buffers = [host[int(row) : int(row) + int(n)] for _, _, n, row in req_rows]
                _move_pwritev(fd, buffers, int(req_rows[0, 1]) * size)

    def drain(self) -> None:
        """Flush all staged rows, wait for every background write, and close all open files."""
        self._flush()
        while self.pending:
            future, slot, _ = self.pending.popleft()
            future.result()
            self.free.append(slot)
        for fds in self.req_fds.values():
            for fd in fds.values():
                os.close(fd)
        self.req_fds.clear()
        self.req_index.clear()
        self.next_position.clear()
        self.req_stop_info.clear()
        self.half = 0
        self.layer_rows = 0
        self.sample_rows = 0
        self.layer_tables = []
        self.sample_tables = []
        self.half_req_nums = set()
        self.copy_events = [None, None]


def _drain_all_rings() -> None:
    for ring in _active_rings:
        try:
            ring.drain()
        except Exception:  # noqa: BLE001 — shutdown best-effort
            logger.exception("sampler_replay: drain failed during exit")


atexit.register(_drain_all_rings)


# ---------------------------------------------------------------- Protocol & Serving patches


def _add_pydantic_or_attr_field(
    cls: type, name: str, annotation: Any, default: Any, description: str | None = None
) -> bool:
    if hasattr(cls, "model_fields"):
        if name in cls.model_fields:
            return False
        from pydantic.fields import FieldInfo  # noqa: PLC0415 — optional vLLM/pydantic dependency

        cls.model_fields[name] = FieldInfo(annotation=annotation, default=default, description=description)
        cls.__annotations__ = {**getattr(cls, "__annotations__", {}), name: annotation}
        cls.model_rebuild(force=True)
        return True
    if hasattr(cls, name):
        return False
    setattr(cls, name, default)
    return True


def _validate_request_sampling(sampling_params: Any, requested_fields: tuple[str, ...]) -> None:
    if "logits" not in requested_fields:
        return
    sp = sampling_params
    ok = (
        getattr(sp, "temperature", 1.0) == 1.0
        and getattr(sp, "top_p", 1.0) == 1.0
        and getattr(sp, "top_k", -1) in (0, -1)
        and getattr(sp, "min_p", 0.0) == 0.0
        and getattr(sp, "presence_penalty", 0.0) == 0.0
        and getattr(sp, "frequency_penalty", 0.0) == 0.0
        and getattr(sp, "repetition_penalty", 1.0) == 1.0
        and getattr(sp, "logit_bias", None) is None
        and getattr(sp, "allowed_token_ids", None) is None
        and not getattr(sp, "bad_words", None)
        and getattr(sp, "min_tokens", 0) == 0
    )
    if not ok:
        raise ValueError("sampler_replay 'logits' requires plain sampling (temperature=1, top_p=1, no filters/penalties)")


def _patch_protocol(protocol_mod: Any, active_fields: tuple[str, ...]) -> None:
    req_cls = getattr(protocol_mod, "ChatCompletionRequest", None)
    choice_cls = getattr(protocol_mod, "ChatCompletionResponseChoice", None)
    resp_cls = getattr(protocol_mod, "ChatCompletionResponse", None)

    if req_cls is not None:
        added_key = _add_pydantic_or_attr_field(
            req_cls,
            "sampler_replay_key",
            str | None,
            None,
            "(halo) Shared file path prefix where vLLM writes Sampler Replay BF16 files for this request.",
        )
        _add_pydantic_or_attr_field(
            req_cls,
            "sampler_replay_fields",
            list[str] | None,
            None,
            "(halo) Subset of ['layers', 'final', 'logits'] required for this request.",
        )
        orig_to_sp = getattr(req_cls, "to_sampling_params", None)
        if added_key and orig_to_sp is not None and not getattr(orig_to_sp, "_halo_replay_wrapped", False):
            @wraps(orig_to_sp)
            def _to_sampling_params(self, *args, **kwargs):
                sampling_params = orig_to_sp(self, *args, **kwargs)
                key = getattr(self, "sampler_replay_key", None)
                if key:
                    req_fields = tuple(getattr(self, "sampler_replay_fields", None) or active_fields)
                    missing = [f for f in req_fields if f not in active_fields]
                    if missing:
                        raise ValueError(
                            f"Request asked for sampler_replay_fields={list(req_fields)}, but server has "
                            f"{ENV_VAR}={','.join(active_fields)!r} (missing {missing})."
                        )
                    _validate_request_sampling(sampling_params, req_fields)
                    extra = dict(getattr(sampling_params, "extra_args", None) or {})
                    extra["sampler_replay_key"] = key
                    sampling_params.extra_args = extra
                return sampling_params

            _to_sampling_params._halo_replay_wrapped = True  # type: ignore[attr-defined]
            req_cls.to_sampling_params = _to_sampling_params

    if choice_cls is not None:
        added_choice = _add_pydantic_or_attr_field(choice_cls, "sampler_replay_key", str | None, None)
        if added_choice and resp_cls is not None and hasattr(resp_cls, "model_rebuild"):
            resp_cls.model_rebuild(force=True)


def _patch_serving(serving_mod: Any, active_fields: tuple[str, ...]) -> None:
    serving_cls = getattr(serving_mod, "OpenAIServingChat", None)
    if serving_cls is None:
        return
    orig_full = getattr(serving_cls, "chat_completion_full_generator", None)
    if orig_full is None or getattr(orig_full, "_halo_replay_wrapped", False):
        return
    full_sig = inspect.signature(orig_full)

    @wraps(orig_full)
    async def _chat_completion_full_generator(self, *args, **kwargs):
        bound = full_sig.bind_partial(self, *args, **kwargs)
        request = bound.arguments.get("request")
        key = getattr(request, "sampler_replay_key", None) if request is not None else None
        req_fields = tuple(getattr(request, "sampler_replay_fields", None) or active_fields) if key else ()
        response = await orig_full(self, *args, **kwargs)
        if key and hasattr(response, "choices") and all(os.path.isfile(f"{key}.{f}") for f in req_fields):
            for choice in response.choices:
                if getattr(choice, "sampler_replay_key", None) is None:
                    choice.sampler_replay_key = key
        return response

    _chat_completion_full_generator._halo_replay_wrapped = True  # type: ignore[attr-defined]
    serving_cls.chat_completion_full_generator = _chat_completion_full_generator


# ---------------------------------------------------------------- Worker & Runner patches (V2 + V1)


def _find_text_decoder(model: Any) -> tuple[Any, Any]:
    """Locate ``(layers, norm)`` on a vLLM model (handles causal LMs and multimodal wrappers like Gemma 4)."""
    candidate = model
    seen: set[int] = set()
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        layers = getattr(candidate, "layers", None)
        norm = getattr(candidate, "norm", None) or getattr(candidate, "final_layernorm", None)
        if layers is not None and norm is not None:
            return layers, norm
        candidate = (
            getattr(candidate, "language_model", None)
            or getattr(candidate, "model", None)
            or getattr(candidate, "transformer", None)
        )
    raise RuntimeError(f"sampler_replay: cannot locate decoder layers and final norm on {type(model).__name__}")


def _tp_rank(runner: Any) -> int:
    parallel_cfg = getattr(runner, "parallel_config", None)
    if parallel_cfg is None or getattr(parallel_cfg, "tensor_parallel_size", 1) == 1:
        return 0
    try:
        from vllm.distributed import get_tensor_model_parallel_rank  # noqa: PLC0415 — vLLM-only lazy import

        return int(get_tensor_model_parallel_rank())
    except Exception:  # noqa: BLE001
        return int(getattr(runner, "rank", 0))


def _install_model_capture(runner: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    """Wire capture hooks onto ``runner.model`` for ``fields``; returns mutable per-step capture slot."""
    captured: dict[str, Any] = {"layers": None, "final": None, "logits": None, "uses_aux": False}
    model = runner.model

    if "layers" in fields:
        text_cfg = getattr(runner.model_config, "hf_text_config", None) or runner.model_config.hf_config
        num_layers = int(text_cfg.num_hidden_layers)
        if hasattr(model, "set_aux_hidden_state_layers") and hasattr(runner, "use_aux_hidden_state_outputs"):
            runner.use_aux_hidden_state_outputs = True
            model.set_aux_hidden_state_layers(tuple(range(num_layers + 1)))
            captured["uses_aux"] = True
        else:
            layers, norm = _find_text_decoder(model)
            captured["layer_buf"] = [None] * (len(layers) + 1)

            def _make_pre_hook(layer_idx: int):
                def _pre_hook(_mod, args):
                    if not args:
                        return
                    # vLLM decoder layers pass (positions, hidden_states, residual) or (hidden_states, residual).
                    if len(args) >= 3 and isinstance(args[1], torch.Tensor) and args[1].ndim >= 2:
                        hidden, residual = args[1], args[2]
                    elif len(args) >= 2 and isinstance(args[0], torch.Tensor) and args[0].ndim >= 2:
                        hidden, residual = args[0], args[1] if isinstance(args[1], torch.Tensor) else None
                    else:
                        hidden, residual = args[0], None
                    if isinstance(hidden, torch.Tensor):
                        stream = (hidden + residual) if isinstance(residual, torch.Tensor) else hidden
                        captured["layer_buf"][layer_idx] = stream.detach()

                return _pre_hook

            for i, layer in enumerate(layers):
                layer.register_forward_pre_hook(_make_pre_hook(i))
            norm.register_forward_pre_hook(_make_pre_hook(len(layers)))
            logger.warning(
                "sampler_replay: %s has no set_aux_hidden_state_layers; installed Python layer pre-hooks "
                "(serve with --enforce-eager so CUDA graphs do not bypass them).",
                type(model).__name__,
            )

    if ("final" in fields or "logits" in fields) and hasattr(model, "compute_logits"):
        orig_compute_logits = model.compute_logits

        @wraps(orig_compute_logits)
        def _wrapped_compute_logits(hidden_states, *args, **kwargs):
            if "final" in fields and isinstance(hidden_states, torch.Tensor):
                captured["final"] = hidden_states.detach()
            out = orig_compute_logits(hidden_states, *args, **kwargs)
            if "logits" in fields and isinstance(out, torch.Tensor):
                captured["logits"] = out.detach()
            return out

        model.compute_logits = _wrapped_compute_logits

    return captured


def _eos_token_ids(runner: Any) -> set[int]:
    model_cfg = getattr(runner, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_text_config", None) or getattr(model_cfg, "hf_config", None)
    eos = getattr(hf_cfg, "eos_token_id", None)
    if eos is None:
        return set()
    if isinstance(eos, int):
        return {eos}
    return {int(t) for t in eos if t is not None}


def _snapshot_pre_step_starts(runner: Any, scheduler_output: Any) -> dict[str, int]:
    """Capture pre-step computed token counts before ``orig_execute`` runs (guards V2 in-place state updates)."""
    starts: dict[str, int] = {}
    for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
        rid = getattr(new_req, "req_id", None)
        if rid is not None:
            starts[rid] = int(getattr(new_req, "num_computed_tokens", 0))
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        c_ids = getattr(cached, "req_ids", ()) or ()
        c_pos = getattr(cached, "num_computed_tokens", ()) or ()
        for rid, pos in zip(c_ids, c_pos, strict=False):
            starts[rid] = int(pos)
    req_states = getattr(runner, "req_states", None)
    if req_states is not None and hasattr(req_states, "req_id_to_index") and hasattr(req_states, "num_computed_tokens"):
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        for rid in scheduled:
            if rid not in starts:
                idx = req_states.req_id_to_index.get(rid)
                if idx is not None:
                    starts[rid] = int(req_states.num_computed_tokens[idx])
    return starts


def _extract_stop_info(sp: Any, eos_ids: set[int]) -> tuple[int | None, set[int]]:
    if sp is None:
        return None, set(eos_ids)
    max_tokens = getattr(sp, "max_tokens", None)
    stop_ids = set(getattr(sp, "stop_token_ids", None) or ())
    if not getattr(sp, "ignore_eos", False):
        stop_ids |= eos_ids
    return (int(max_tokens) if max_tokens is not None else None), stop_ids


def _extract_step_layout(
    runner: Any, scheduler_output: Any, pre_starts: dict[str, int] | None = None
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    dict[str, dict[str, Any] | None],
    dict[str, tuple[int | None, set[int]]],
    list[str],
]:
    """Read this step's request ids, starting positions, token counts, discard mask, extra_args, stop info, and
    finished ids across both vLLM V1 and Model Runner V2."""
    eos_ids = _eos_token_ids(runner)
    # V1 layout (runner.input_batch + runner.query_start_loc + runner.requests).
    input_batch = getattr(runner, "input_batch", None)
    if input_batch is not None and hasattr(input_batch, "req_ids"):
        num_reqs = int(input_batch.num_reqs)
        req_ids = list(input_batch.req_ids[:num_reqs])
        bounds = runner.query_start_loc.np[: num_reqs + 1]
        starts = np.asarray(input_batch.num_computed_tokens_cpu[:num_reqs], dtype=np.int64)
        counts = np.diff(bounds).astype(np.int64)
        discard = getattr(runner, "discard_request_mask", None)
        discard_np = discard.np[:num_reqs] if discard is not None and hasattr(discard, "np") else None
        extra = {}
        stop_info = {}
        for rid in req_ids:
            sp = getattr(runner.requests.get(rid), "sampling_params", None)
            extra[rid] = getattr(sp, "extra_args", None)
            stop_info[rid] = _extract_stop_info(sp, eos_ids)
        finished = list(getattr(scheduler_output, "finished_req_ids", ()) or ())
        return req_ids, starts, counts, discard_np, extra, stop_info, finished

    # Model Runner V2 layout (runner.req_states + scheduler_output.num_scheduled_tokens).
    req_states = getattr(runner, "req_states", None)
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
    if req_states is not None and isinstance(scheduled, dict):
        req_ids = list(scheduled.keys())
        counts = np.array([int(scheduled[r]) for r in req_ids], dtype=np.int64)
        snap = pre_starts or {}
        new_sp = {
            getattr(nr, "req_id", None): getattr(nr, "sampling_params", None)
            for nr in (getattr(scheduler_output, "scheduled_new_reqs", ()) or ())
        }
        starts_list = []
        extra = {}
        stop_info = {}
        for rid in req_ids:
            if rid in snap:
                starts_list.append(snap[rid])
            else:
                idx = req_states.req_id_to_index.get(rid) if hasattr(req_states, "req_id_to_index") else None
                if idx is not None and hasattr(req_states, "num_computed_tokens"):
                    starts_list.append(max(0, int(req_states.num_computed_tokens[idx]) - int(scheduled[rid])))
                else:
                    starts_list.append(0)
            req_meta = (
                req_states.req_id_to_req.get(rid)
                if hasattr(req_states, "req_id_to_req")
                else getattr(runner, "requests", {}).get(rid)
            )
            sp = getattr(req_meta, "sampling_params", None) or new_sp.get(rid)
            extra[rid] = getattr(sp, "extra_args", None)
            stop_info[rid] = _extract_stop_info(sp, eos_ids)
        finished = list(getattr(scheduler_output, "finished_req_ids", ()) or ())
        return req_ids, np.array(starts_list, dtype=np.int64), counts, None, extra, stop_info, finished

    raise RuntimeError(
        f"sampler_replay: unsupported vLLM runner layout on {type(runner).__name__}; cannot read scheduled token spans"
    )


def _patch_runner_cls(runner_cls: type, active_fields: tuple[str, ...]) -> None:
    if getattr(runner_cls, "_halo_sampler_replay_patched", False):
        return
    orig_load = runner_cls.load_model
    orig_execute = runner_cls.execute_model
    orig_sample = getattr(runner_cls, "sample_tokens", None)

    @wraps(orig_load)
    def _load_model(self, *args, **kwargs):
        _interleave_numa()
        result = orig_load(self, *args, **kwargs)
        if _tp_rank(self) != 0:
            self._halo_replay_ring = None
            return result
        if getattr(self, "speculative_config", None) is not None:
            raise RuntimeError("sampler_replay: speculative decoding is not supported")
        dtype = getattr(self.model_config, "dtype", None)
        if dtype != torch.bfloat16:
            raise RuntimeError(f"sampler_replay: requires bfloat16 model dtype, got {dtype}")
        if getattr(self.parallel_config, "pipeline_parallel_size", 1) != 1:
            raise RuntimeError("sampler_replay: pipeline_parallel_size > 1 is not supported")

        text_cfg = getattr(self.model_config, "hf_text_config", None) or self.model_config.hf_config
        rows = int(self.scheduler_config.max_num_batched_tokens)
        vocab = int(self.model_config.get_vocab_size())
        samples = rows
        if "logits" in active_fields:
            samples = max(int(self.scheduler_config.max_num_seqs), min(rows, (1 << 29) // (2 * vocab)))

        self._halo_replay_captured = _install_model_capture(self, active_fields)
        ring = SamplerReplayRing(
            active_fields,
            layer_capacity=rows,
            sample_capacity=samples,
            max_len=int(self.model_config.max_model_len),
            num_layers=int(text_cfg.num_hidden_layers),
            hidden_size=int(self.model_config.get_hidden_size()),
            vocab_size=vocab,
            device=torch.device(self.device),
        )
        self._halo_replay_ring = ring
        _active_rings.append(ring)
        logger.info("Halo Sampler Replay capture active on %s: fields=%s", type(self).__name__, active_fields)
        return result

    @wraps(orig_execute)
    def _execute_model(self, scheduler_output, *args, **kwargs):
        ring: SamplerReplayRing | None = getattr(self, "_halo_replay_ring", None)
        captured: dict[str, Any] | None = getattr(self, "_halo_replay_captured", None)
        pre_starts = _snapshot_pre_step_starts(self, scheduler_output) if ring is not None else None
        if ring is not None and captured is not None:
            captured["final"] = None
            captured["logits"] = None
            if "layer_buf" in captured:
                captured["layer_buf"] = [None] * len(captured["layer_buf"])
        out = orig_execute(self, scheduler_output, *args, **kwargs)
        if ring is None or captured is None:
            return out

        req_ids, starts, counts, discard, extra, stop_info, finished = _extract_step_layout(
            self, scheduler_output, pre_starts
        )
        state = getattr(self, "execute_model_state", None)
        layers = None
        if "layers" in active_fields:
            if captured["uses_aux"] and state is not None and getattr(state, "aux_hidden_states", None) is not None:
                layers = state.aux_hidden_states
            elif "layer_buf" in captured and all(t is not None for t in captured["layer_buf"]):
                layers = captured["layer_buf"]
        final = captured["final"]
        if final is None and state is not None:
            final = getattr(state, "sample_hidden_states", None)
        logits = captured["logits"]
        if logits is None and state is not None:
            logits = getattr(state, "logits", None)

        if req_ids and (layers is not None or final is not None or logits is not None):
            ring.capture_step(
                req_ids,
                starts,
                counts,
                layers=layers,
                final=final,
                logits=logits,
                discard_mask=discard,
                extra_args_by_req=extra,
                stop_info_by_req=stop_info,
                flush_async=True,
            )
        if out is not None and hasattr(out, "sampled_token_ids") and hasattr(out, "req_ids"):
            ring.wait_if_sampled_done(list(out.req_ids), out.sampled_token_ids)
        if finished:
            ring.finish_requests(finished)
        return out

    runner_cls.load_model = _load_model
    runner_cls.execute_model = _execute_model
    if orig_sample is not None:
        @wraps(orig_sample)
        def _sample_tokens(self, *args, **kwargs):
            out = orig_sample(self, *args, **kwargs)
            ring: SamplerReplayRing | None = getattr(self, "_halo_replay_ring", None)
            if ring is not None and out is not None and hasattr(out, "sampled_token_ids") and hasattr(out, "req_ids"):
                ring.wait_if_sampled_done(list(out.req_ids), out.sampled_token_ids)
            return out

        runner_cls.sample_tokens = _sample_tokens
    runner_cls._halo_sampler_replay_patched = True


def _patch_worker_cls(worker_cls: type) -> None:
    if getattr(worker_cls, "_halo_sampler_replay_patched", False):
        return
    orig_sleep = getattr(worker_cls, "sleep", None)
    if orig_sleep is None:
        return

    @wraps(orig_sleep)
    def _sleep(self, *args, **kwargs):
        _drain_all_rings()
        return orig_sleep(self, *args, **kwargs)

    worker_cls.sleep = _sleep
    worker_cls._halo_sampler_replay_patched = True


def apply() -> None:
    """Idempotently patch imported vLLM protocol, serving, runner, and worker modules when enabled via env."""
    active_fields = configured_fields()
    if not active_fields:
        return
    if (mod := sys.modules.get(_PROTOCOL_MOD)) is not None:
        _patch_protocol(mod, active_fields)
    if (mod := sys.modules.get(_SERVING_MOD)) is not None:
        _patch_serving(mod, active_fields)
    for runner_mod_name in (_V2_RUNNER_MOD, _V1_RUNNER_MOD):
        if (mod := sys.modules.get(runner_mod_name)) is not None:
            runner_cls = getattr(mod, "GPUModelRunner", None)
            if runner_cls is not None:
                _patch_runner_cls(runner_cls, active_fields)
    if (mod := sys.modules.get(_WORKER_MOD)) is not None:
        worker_cls = getattr(mod, "Worker", None)
        if worker_cls is not None:
            _patch_worker_cls(worker_cls)
