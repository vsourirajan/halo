"""Trainer-side Sampler Replay: background ``preadv`` read-ahead into pinned host buffers, model-agnostic STE hooks
for ``layers`` / ``final`` / ``logits``, Activation Trust Weighting tracking, and async file cleanup."""

from __future__ import annotations

import atexit
import contextlib
import logging
import math
import mmap
import os
import subprocess
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from halo.configs.grpo import SAMPLER_REPLAY_FIELDS, SamplerReplayField
from halo.models.introspection.module_tree import decoder_layers, embedding_module, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, unwrap_framework_wrappers
from halo.trainers.grpo.objective.sampler_replay import AtwResult, atw_weights_from_cosine, ste_replace

logger = logging.getLogger(__name__)

_READER_THREADS = 8
_FINAL_NORM_ATTRS = ("norm", "final_layernorm", "ln_f")


class ReplayTurn(NamedTuple):
    """One training row's recorded Sampler Replay file prefix and sequence lengths."""

    key: str
    prompt_len: int
    completion_len: int
    engine_prompt_len: int | None = None


@dataclass(frozen=True)
class RolloutSamplerReplay:
    """Round-scoped table of :class:`ReplayTurn` entries aligned with the round's training rows."""

    turns: list[ReplayTurn | None]
    fields: tuple[SamplerReplayField, ...]
    max_prompt_len: int
    max_completion_len: int
    span_lens: list[int] | None = None

    def __len__(self) -> int:
        return len(self.turns)

    def keys(self) -> list[str]:
        return [t.key for t in self.turns if t is not None]


class _LoadedMicrobatch(NamedTuple):
    """GPU-resident replay tensors for one micro-batch, keyed by forward layout."""

    mode: Literal["dense", "packed", "padded"]
    row_ids: tuple[int, ...]
    # Dense: list[dict[field, (positions, values)]] per row; packed/padded: single dict[field, (idx, values)].
    payload: Any
    # For ATW: per-row prompt_len, completion_len, has_layers, and forwarded span length.
    row_shapes: list[tuple[int, int, bool, int]]  # (prompt_len, completion_len, has_layers, span_len)
    full_width: int
    ready: Any  # torch.cuda.Event | None


def _as_int16_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.view(torch.int16).numpy()


def _move_preadv(fd: int, buf: np.ndarray, offset: int) -> None:
    """Read into ``buf`` from ``fd`` at ``offset``, resuming short reads."""
    view = memoryview(buf).cast("B")
    pos = 0
    total = len(view)
    while pos < total:
        n = os.preadv(fd, [view[pos:]], offset + pos)
        if n <= 0:
            raise OSError(f"sampler_replay: os.preadv returned {n} at offset {offset + pos} (expected {total - pos})")
        pos += n


def _pread_slice(path: str, offset: int, out: np.ndarray) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        _move_preadv(fd, out, offset)
    finally:
        os.close(fd)


class PinnedReadBufferPool:
    """Reusable per-field ``mmap`` + ``cudaHostRegister`` pinned host buffers, avoiding PyTorch's power-of-two
    pinned-cache growth."""

    def __init__(self) -> None:
        self._buffers: dict[str, tuple[torch.Tensor, mmap.mmap, bool]] = {}

    def acquire(self, field: str, nbytes: int, *, cuda: bool) -> torch.Tensor:
        if not cuda:
            return torch.empty(max(nbytes, 1), dtype=torch.uint8)[:nbytes]
        existing = self._buffers.get(field)
        if existing is None or existing[0].numel() < nbytes:
            self._release(field)
            size = max(nbytes, 1)
            mapping = mmap.mmap(-1, size)
            buf = torch.frombuffer(mapping, dtype=torch.uint8)
            cudart = torch.cuda.cudart()
            err = cudart.cudaHostRegister(buf.data_ptr(), buf.numel(), 0)
            if err != cudart.cudaError.success:
                del buf
                mapping.close()
                raise RuntimeError(f"sampler_replay: cudaHostRegister of {size} bytes failed with code {err}")
            self._buffers[field] = (buf, mapping, True)
        return self._buffers[field][0][:nbytes]

    def _release(self, field: str) -> None:
        entry = self._buffers.pop(field, None)
        if entry is None:
            return
        buf, mapping, registered = entry
        if registered:
            cudart = torch.cuda.cudart()
            cudart.cudaHostUnregister(buf.data_ptr())
        del buf
        mapping.close()

    def close(self) -> None:
        for field in list(self._buffers):
            self._release(field)


class AsyncReplayFileCleaner:
    """Deletes trained Sampler Replay files in a background child process so freeing tmpfs/disk pages never blocks
    training; waits on prior deletion and at process exit."""

    def __init__(self) -> None:
        self._pending: list[subprocess.Popen] = []
        atexit.register(self.wait)

    def delete_keys(self, keys: Sequence[str], fields: Sequence[str] = SAMPLER_REPLAY_FIELDS) -> None:
        self.wait()
        paths = [f"{key}.{field}" for key in keys for field in fields if os.path.exists(f"{key}.{field}")]
        if paths:
            self._pending.append(subprocess.Popen(["rm", "-f", *paths]))

    def wait(self) -> None:
        while self._pending:
            proc = self._pending.pop()
            proc.wait()


def _resolve_final_norm(backbone: nn.Module) -> nn.Module:
    for attr in _FINAL_NORM_ATTRS:
        mod = getattr(backbone, attr, None)
        if mod is not None:
            return mod
    raise ValueError(
        f"Sampler Replay could not locate the final norm on {type(backbone).__name__} (tried {_FINAL_NORM_ATTRS})."
    )


def _turn_file_offsets(turn: ReplayTurn, field: str) -> tuple[int, int, int]:
    """``(file_start_row, row_start_pos, num_rows)`` for ``turn`` in ``field``.

    ``layers`` covers positions ``0 .. p + c - 2`` (all positions except the trailing token); ``final`` and
    ``logits`` cover sampling positions ``p - 1 .. p + c - 2`` (one per completion token)."""
    p, c = turn.prompt_len, turn.completion_len
    ep = turn.engine_prompt_len if turn.engine_prompt_len is not None else p
    if field == "layers":
        if ep == p:
            return 0, 0, max(p + c - 1, 0)
        # Prompt length drifted by a token: still align the completion sampling positions.
        return max(ep - 1, 0), max(p - 1, 0), c
    return max(ep - 1, 0), max(p - 1, 0), c


class SamplerReplayPrefetcher:
    """Overlaps ``preadv`` + side-stream H2D copies of micro-batch ``i + 1`` with micro-batch ``i`` training."""

    def __init__(
        self,
        *,
        fields: tuple[SamplerReplayField, ...],
        num_layers: int,
        hidden_size: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        self._fields = fields
        self._device = device
        self._trailing = {
            "layers": (num_layers + 1, hidden_size),
            "final": (hidden_size,),
            "logits": (vocab_size,),
        }
        self._pool = PinnedReadBufferPool()
        self._fetch_exec = ThreadPoolExecutor(max_workers=1)
        self._read_exec = ThreadPoolExecutor(max_workers=_READER_THREADS)
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self._copied_event: Any = None
        self._plan: deque[tuple[RolloutSamplerReplay, tuple[int, ...], Literal["dense", "packed", "padded"]]] = deque()
        self._in_flight: Future[_LoadedMicrobatch] | None = None

    def schedule_round(
        self,
        replay: RolloutSamplerReplay,
        microbatch_row_ids: Sequence[Sequence[int]],
        mode: Literal["dense", "packed", "padded"],
    ) -> None:
        """Reset any previous plan and begin fetching the first micro-batch immediately."""
        self.clear()
        for row_ids in microbatch_row_ids:
            self._plan.append((replay, tuple(int(r) for r in row_ids), mode))
        if self._plan:
            self._in_flight = self._fetch_exec.submit(self._fetch, *self._plan.popleft())

    def acquire(
        self,
        replay: RolloutSamplerReplay,
        row_ids: Sequence[int],
        mode: Literal["dense", "packed", "padded"],
    ) -> _LoadedMicrobatch:
        """Return GPU-ready replay tensors for ``row_ids``, using read-ahead when queued and advancing the queue."""
        key = tuple(int(r) for r in row_ids)
        loaded: _LoadedMicrobatch | None = None
        if self._in_flight is not None:
            candidate = self._in_flight.result()
            self._in_flight = None
            if candidate.row_ids == key and candidate.mode == mode:
                loaded = candidate
            else:
                self._plan.clear()
        if loaded is None:
            loaded = self._fetch(replay, key, mode)
        if loaded.ready is not None:
            current = torch.cuda.current_stream()
            current.wait_event(loaded.ready)
            self._record_stream(loaded.payload, current)
        if self._plan:
            self._in_flight = self._fetch_exec.submit(self._fetch, *self._plan.popleft())
        return loaded

    def clear(self) -> None:
        self._plan.clear()
        if self._in_flight is not None:
            self._in_flight.result()
            self._in_flight = None

    def close(self) -> None:
        self.clear()
        if self._copied_event is not None:
            self._copied_event.synchronize()
            self._copied_event = None
        self._pool.close()
        self._fetch_exec.shutdown(wait=True)
        self._read_exec.shutdown(wait=True)

    @staticmethod
    def _record_stream(payload: Any, stream: Any) -> None:
        if isinstance(payload, list):
            for entry in payload:
                SamplerReplayPrefetcher._record_stream(entry, stream)
            return
        if isinstance(payload, dict):
            for pair in payload.values():
                for tensor in pair:
                    if isinstance(tensor, torch.Tensor):
                        tensor.record_stream(stream)

    def _fetch(
        self,
        replay: RolloutSamplerReplay,
        row_ids: tuple[int, ...],
        mode: Literal["dense", "packed", "padded"],
    ) -> _LoadedMicrobatch:
        cuda = self._device.type == "cuda"
        if cuda:
            torch.cuda.set_device(self._device)
            if self._copied_event is not None:
                self._copied_event.synchronize()
                self._copied_event = None

        turns = [replay.turns[r] if 0 <= r < len(replay.turns) else None for r in row_ids]
        span_lens = replay.span_lens
        row_span_lens = [
            span_lens[r]
            if span_lens is not None and 0 <= r < len(span_lens)
            else ((t.prompt_len + t.completion_len) if t is not None else 2)
            for r, t in zip(row_ids, turns, strict=True)
        ]
        row_shapes = [
            (t.prompt_len, t.completion_len, os.path.isfile(f"{t.key}.layers"), slen)
            if t is not None
            else (0, 0, False, slen)
            for t, slen in zip(turns, row_span_lens, strict=True)
        ]

        # Build per-field read jobs and index maps.
        host_bufs: dict[str, torch.Tensor] = {}
        reads: list[tuple[str, int, np.ndarray]] = []
        # For each field: slices per row in host_bufs[field], plus target positions.
        row_slices: dict[str, list[tuple[int, int, int]]] = {f: [] for f in self._fields}  # (buf_lo, buf_hi, pos_start)
        for field in self._fields:
            trailing = self._trailing[field]
            row_bytes = 2 * math.prod(trailing)
            counts: list[int] = []
            specs: list[tuple[str, int, int, int] | None] = []
            for turn in turns:
                if turn is None:
                    counts.append(0)
                    specs.append(None)
                    continue
                path = f"{turn.key}.{field}"
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"Sampler Replay file {path!r} is missing for a training row; ensure vLLM flushed it and "
                        "both containers share HALO_SAMPLER_REPLAY_DIR."
                    )
                file_start, pos_start, n_rows = _turn_file_offsets(turn, field)
                counts.append(n_rows)
                specs.append((path, file_start * row_bytes, pos_start, n_rows))
            total = sum(counts)
            shape = (total, *trailing)
            raw = self._pool.acquire(field, 2 * math.prod(shape), cuda=cuda)
            host = raw.view(torch.bfloat16).view(shape)
            host_bufs[field] = host
            arr = _as_int16_numpy(host)
            cursor = 0
            for spec in specs:
                if spec is None or spec[3] == 0:
                    row_slices[field].append((cursor, cursor, 0))
                    continue
                path, byte_off, pos_start, n_rows = spec
                reads.append((path, byte_off, arr[cursor : cursor + n_rows]))
                row_slices[field].append((cursor, cursor + n_rows, pos_start))
                cursor += n_rows

        if reads:
            list(self._read_exec.map(_pread_slice, *zip(*reads, strict=True)))

        # Pack into device tensors according to the forward layout.
        if mode == "dense":
            cpu_payload: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in turns]
            for field in self._fields:
                host = host_bufs[field]
                for i, (lo, hi, pos_start) in enumerate(row_slices[field]):
                    if hi > lo:
                        pos = torch.arange(pos_start, pos_start + (hi - lo), dtype=torch.long)
                        cpu_payload[i][field] = (pos, host[lo:hi])
        elif mode == "packed":
            # Concatenated dense rows: row i starts at offset sum_{j<i} span_len[j].
            packed_offsets: list[int] = []
            running = 0
            for slen in row_span_lens:
                packed_offsets.append(running)
                running += slen
            cpu_payload_single: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for field in self._fields:
                host = host_bufs[field]
                pos_parts = [
                    torch.arange(packed_offsets[i] + pos_start, packed_offsets[i] + pos_start + (hi - lo), dtype=torch.long)
                    for i, (lo, hi, pos_start) in enumerate(row_slices[field])
                    if hi > lo
                ]
                if pos_parts:
                    cpu_payload_single[field] = (torch.cat(pos_parts), host)
            cpu_payload = cpu_payload_single  # type: ignore[assignment]
        else:
            # Padded: left-padded prompts, row i starts at max_prompt_len - p_i.
            cpu_payload_padded: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for field in self._fields:
                host = host_bufs[field]
                b_parts, t_parts = [], []
                for i, (lo, hi, pos_start) in enumerate(row_slices[field]):
                    turn = turns[i]
                    if hi > lo and turn is not None:
                        col_start = (replay.max_prompt_len - turn.prompt_len) + pos_start
                        b_parts.append(torch.full((hi - lo,), i, dtype=torch.long))
                        t_parts.append(torch.arange(col_start, col_start + (hi - lo), dtype=torch.long))
                if b_parts:
                    cpu_payload_padded[field] = (torch.cat(b_parts), torch.cat(t_parts), host)
            cpu_payload = cpu_payload_padded  # type: ignore[assignment]

        full_width = replay.max_prompt_len + replay.max_completion_len
        if not cuda:
            return _LoadedMicrobatch(
                mode=mode, row_ids=row_ids, payload=cpu_payload, row_shapes=row_shapes, full_width=full_width, ready=None
            )

        with torch.cuda.stream(self._stream):
            gpu_payload = self._to_device(cpu_payload)
            ready = torch.cuda.Event()
            ready.record()
        self._copied_event = ready
        return _LoadedMicrobatch(
            mode=mode, row_ids=row_ids, payload=gpu_payload, row_shapes=row_shapes, full_width=full_width, ready=ready
        )

    def _to_device(self, obj: Any) -> Any:
        if isinstance(obj, list):
            return [self._to_device(item) for item in obj]
        if isinstance(obj, dict):
            return {k: self._to_device(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(
                (t.pin_memory() if not t.is_pinned() else t).to(self._device, non_blocking=True)
                if isinstance(t, torch.Tensor)
                else t
                for t in obj
            )
        return obj


class SamplerReplayInjector:
    """Model-agnostic forward hook injector for ``layers``, ``final``, and ``logits`` STE replay plus ATW cosine
    tracking. Hooks stay installed and are zero-cost when disarmed."""

    def __init__(
        self,
        model: nn.Module,
        fields: tuple[SamplerReplayField, ...],
        *,
        atw_threshold: float | None = None,
    ) -> None:
        unwrapped = unwrap_framework_wrappers(model)
        backbone = hidden_state_backbone(unwrapped)
        if backbone is None:
            raise ValueError(f"Sampler Replay could not locate a hidden-state backbone on {type(unwrapped).__name__}.")
        layers = decoder_layers(backbone)
        if layers is None or len(layers) == 0:
            raise ValueError(f"Sampler Replay found no decoder layers on {type(backbone).__name__}.")
        norm = _resolve_final_norm(backbone)
        lm_head = embedding_module(base_transformers_model(unwrapped), "output")
        if "logits" in fields and lm_head is None:
            raise ValueError(f"Sampler Replay 'logits' requires an output embedding on {type(unwrapped).__name__}.")

        self.fields = fields
        self.atw_threshold = atw_threshold
        self.num_layers = len(layers)
        text_cfg = getattr(getattr(unwrapped, "config", None), "get_text_config", lambda: unwrapped.config)()
        self.hidden_size = int(text_cfg.hidden_size)
        self.vocab_size = int(lm_head.weight.shape[0]) if lm_head is not None else int(text_cfg.vocab_size)

        self._handles: list[Any] = []
        self._armed: _LoadedMicrobatch | None = None
        self._active_row: int | None = None
        # ATW accumulators indexed by micro-batch row (dense) or flat token position (packed/padded).
        self._atw_lowest: list[torch.Tensor | None] | torch.Tensor | None = None
        self._atw_layer: list[torch.Tensor | None] | torch.Tensor | None = None
        self._atw_seen_layers: list[set[int]] | set[int] | None = None
        self._atw_done: list[bool] | bool = False

        if "layers" in fields:
            for idx, layer in enumerate([*layers, norm]):
                self._handles.append(
                    layer.register_forward_pre_hook(partial(self._on_layer_input, idx), with_kwargs=True)
                )
        if "final" in fields:
            self._handles.append(norm.register_forward_hook(partial(self._on_output, "final")))
        if "logits" in fields and lm_head is not None:
            # prepend=True runs ahead of FSDP2's post-forward hook when lm_head is its own shard unit.
            self._handles.append(lm_head.register_forward_hook(partial(self._on_output, "logits"), prepend=True))

    @property
    def is_armed(self) -> bool:
        return self._armed is not None

    def arm(self, loaded: _LoadedMicrobatch) -> None:
        """Arm replay tensors for one micro-batch; stays armed through backward for GC recomputation."""
        self._armed = loaded
        self._active_row = None
        if self.atw_threshold is None or "layers" not in self.fields:
            self._atw_lowest = None
            self._atw_layer = None
            self._atw_seen_layers = None
            self._atw_done = False
            return
        if loaded.mode == "dense":
            n_rows = len(loaded.row_shapes)
            self._atw_lowest = [None] * n_rows
            self._atw_layer = [None] * n_rows
            self._atw_seen_layers = [set() for _ in range(n_rows)]
            self._atw_done = [False] * n_rows
        else:
            self._atw_lowest = None
            self._atw_layer = None
            self._atw_seen_layers = set()
            self._atw_done = False

    def disarm(self) -> None:
        self._armed = None
        self._active_row = None
        self._atw_lowest = None
        self._atw_layer = None
        self._atw_seen_layers = None
        self._atw_done = False

    def close(self) -> None:
        self.disarm()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @contextlib.contextmanager
    def select_row(self, row_index: int) -> Iterator[None]:
        """Scope dense per-row hooks to ``row_index``; re-entered identically during ``checkpoint_dense_rows``
        backward recomputation."""
        prev = self._active_row
        self._active_row = row_index
        try:
            yield
        finally:
            if (
                self._armed is not None
                and self._armed.mode == "dense"
                and isinstance(self._atw_done, list)
                and 0 <= row_index < len(self._atw_done)
            ):
                self._atw_done[row_index] = True
            self._active_row = prev

    def consume_atw(
        self, batch_size: int, completion_width: int, device: torch.device, active_mask: torch.Tensor
    ) -> AtwResult | None:
        """Pop accumulated ATW state right after the forward pass (before backward) and return ``AtwResult`` padded
        to ``[batch_size, completion_width]``."""
        if self.atw_threshold is None or self._armed is None:
            return None
        loaded = self._armed
        lowest_out = torch.full((batch_size, completion_width), math.inf, dtype=torch.float32, device=device)
        layer_out = torch.zeros((batch_size, completion_width), dtype=torch.long, device=device)

        if loaded.mode == "dense" and isinstance(self._atw_lowest, list) and isinstance(self._atw_layer, list):
            for i, (p_len, c_len, has_layers, _slen) in enumerate(loaded.row_shapes):
                if not has_layers or self._atw_lowest[i] is None:
                    continue
                start = max(p_len - 1, 0)
                n_comp = min(c_len, completion_width, self._atw_lowest[i].numel() - start)
                if n_comp > 0:
                    lowest_out[i, :n_comp] = self._atw_lowest[i][start : start + n_comp]
                    layer_out[i, :n_comp] = self._atw_layer[i][start : start + n_comp]
        elif loaded.mode == "packed" and isinstance(self._atw_lowest, torch.Tensor):
            offset = 0
            for i, (p_len, c_len, has_layers, slen) in enumerate(loaded.row_shapes):
                if has_layers:
                    start = offset + max(p_len - 1, 0)
                    n_comp = min(c_len, completion_width, self._atw_lowest.numel() - start)
                    if n_comp > 0:
                        lowest_out[i, :n_comp] = self._atw_lowest[start : start + n_comp]
                        layer_out[i, :n_comp] = self._atw_layer[start : start + n_comp]
                offset += slen
        elif loaded.mode == "padded" and isinstance(self._atw_lowest, torch.Tensor):
            # Padded lowest is [B, total_width]; completion sampling positions sit at [total_width - completion_width - 1 .. total_width - 2].
            total_w = self._atw_lowest.size(1)
            start = total_w - completion_width - 1
            if start >= 0:
                lowest_out = self._atw_lowest[:, start : start + completion_width]
                layer_out = self._atw_layer[:, start : start + completion_width]

        # Clear ATW accumulators so backward gradient-checkpoint recomputation never touches them.
        self._atw_lowest = None
        self._atw_layer = None
        self._atw_seen_layers = None
        self._atw_done = True if not isinstance(self._atw_done, list) else [True] * len(self._atw_done)

        # Only enforce finiteness on active tokens belonging to rows that carried recorded layers.
        has_row_mask = torch.tensor([has for _, _, has, _ in loaded.row_shapes], dtype=torch.bool, device=device)
        effective_active = active_mask.bool() & has_row_mask.unsqueeze(1)
        weight, distance = atw_weights_from_cosine(lowest_out, self.atw_threshold, effective_active)
        return AtwResult(weight=weight, distance=distance, worst_layer=layer_out)

    def _current_entry(self, field: str) -> tuple[Any, ...] | None:
        loaded = self._armed
        if loaded is None:
            return None
        if loaded.mode == "dense":
            idx = self._active_row
            if idx is None or not (0 <= idx < len(loaded.payload)):
                return None
            return loaded.payload[idx].get(field)
        return loaded.payload.get(field)

    def _record_atw_cosine(
        self,
        layer_idx: int,
        x: torch.Tensor,
        entry: tuple[Any, ...],
        *,
        direct_rec: torch.Tensor | None = None,
    ) -> None:
        """Compare trainer's pre-swap hidden state at ``layer_idx`` (``>= 1``) against recorded ``layers[:, layer_idx]``."""
        if self.atw_threshold is None or layer_idx == 0 or self._armed is None:
            return
        loaded = self._armed
        with torch.no_grad():
            if loaded.mode == "dense":
                row = self._active_row
                if row is None or not isinstance(self._atw_done, list) or self._atw_done[row]:
                    return
                if not isinstance(self._atw_seen_layers, list) or layer_idx in self._atw_seen_layers[row]:
                    return
                self._atw_seen_layers[row].add(layer_idx)
                pos, rec = entry
                if self._atw_lowest[row] is None:
                    n_tok = x.size(1) if x.ndim == 3 else x.size(0)
                    self._atw_lowest[row] = torch.full((n_tok,), math.inf, dtype=torch.float32, device=x.device)
                    self._atw_layer[row] = torch.zeros((n_tok,), dtype=torch.long, device=x.device)
                cur = x[0, pos] if x.ndim == 3 else x[pos]
                cos = F.cosine_similarity(cur.float(), rec[:, layer_idx].float(), dim=-1)
                prev = self._atw_lowest[row][pos]
                self._atw_layer[row][pos] = torch.where(cos < prev, layer_idx - 1, self._atw_layer[row][pos])
                self._atw_lowest[row][pos] = torch.minimum(prev, cos)
                return

            if self._atw_done is True or not isinstance(self._atw_seen_layers, set) or layer_idx in self._atw_seen_layers:
                return
            self._atw_seen_layers.add(layer_idx)
            if loaded.mode == "packed":
                pos, rec = entry
                if self._atw_lowest is None:
                    n_tok = x.size(1) if x.ndim == 3 else x.size(0)
                    self._atw_lowest = torch.full((n_tok,), math.inf, dtype=torch.float32, device=x.device)
                    self._atw_layer = torch.zeros((n_tok,), dtype=torch.long, device=x.device)
                cur = x[0, pos] if x.ndim == 3 else x[pos]
                cos = F.cosine_similarity(cur.float(), rec[:, layer_idx].float(), dim=-1)
                prev = self._atw_lowest[pos]
                self._atw_layer[pos] = torch.where(cos < prev, layer_idx - 1, self._atw_layer[pos])
                self._atw_lowest[pos] = torch.minimum(prev, cos)
            else:
                b_idx, t_idx, rec = entry
                target_rec = direct_rec if direct_rec is not None else rec[:, layer_idx]
                full_t = t_idx + max(0, loaded.full_width - x.size(1))
                if self._atw_lowest is None:
                    self._atw_lowest = torch.full(
                        (x.size(0), loaded.full_width), math.inf, dtype=torch.float32, device=x.device
                    )
                    self._atw_layer = torch.zeros(
                        (x.size(0), loaded.full_width), dtype=torch.long, device=x.device
                    )
                cos = F.cosine_similarity(x[b_idx, t_idx].float(), target_rec.float(), dim=-1)
                prev = self._atw_lowest[b_idx, full_t]
                self._atw_layer[b_idx, full_t] = torch.where(cos < prev, layer_idx - 1, self._atw_layer[b_idx, full_t])
                self._atw_lowest[b_idx, full_t] = torch.minimum(prev, cos)

    def _padded_slice(
        self, x: torch.Tensor, b_idx: torch.Tensor, t_idx: torch.Tensor, rec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Adjust padded column indices when a module receives a ``logits_to_keep``-sliced suffix."""
        loaded = self._armed
        seq_w = x.size(1)
        if loaded is None or seq_w >= loaded.full_width:
            return b_idx, t_idx, rec
        shift = loaded.full_width - seq_w
        adj = t_idx - shift
        keep = (adj >= 0) & (adj < seq_w)
        return b_idx[keep], adj[keep], rec[keep]

    def _on_layer_input(self, layer_idx: int, _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        entry = self._current_entry("layers")
        if entry is None:
            return None
        by_kwarg = False
        if args and isinstance(args[0], torch.Tensor):
            x = args[0]
        elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
            x = kwargs["hidden_states"]
            by_kwarg = True
        else:
            return None
        if len(entry) == 3:
            b_idx, t_idx, rec = entry
            b_idx, t_idx, rec_l = self._padded_slice(x, b_idx, t_idx, rec[:, layer_idx])
            if t_idx.numel() == 0:
                return None
            self._record_atw_cosine(layer_idx, x, (b_idx, t_idx, rec_l.unsqueeze(1)), direct_rec=rec_l)
            swapped = ste_replace(x, t_idx, rec_l, batch_indices=b_idx)
        else:
            pos, rec = entry
            self._record_atw_cosine(layer_idx, x, entry)
            swapped = ste_replace(x, pos, rec[:, layer_idx])
        if by_kwarg:
            return args, {**kwargs, "hidden_states": swapped}
        return (swapped, *args[1:]), kwargs

    def _on_output(self, field: str, _module: nn.Module, _args: tuple[Any, ...], output: Any):
        entry = self._current_entry(field)
        if entry is None or not isinstance(output, torch.Tensor):
            return None
        if len(entry) == 3:
            b_idx, t_idx, rec = entry
            b_idx, t_idx, rec = self._padded_slice(output, b_idx, t_idx, rec)
            if t_idx.numel() == 0:
                return None
            return ste_replace(output, t_idx, rec, batch_indices=b_idx)
        pos, rec = entry
        return ste_replace(output, pos, rec)
