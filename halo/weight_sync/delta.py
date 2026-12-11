"""Delta weight sync (``HALO_WEIGHT_SYNC_DELTA``): each rank keeps its parameter shards' bits as last pushed and XORs
them into the live shards for a push, so the unchanged gather assembles every hub tensor's flipped bits. The forwarding
rank sends a tensor's flipped positions alone; vLLM's ``halo_runtime_delta_sync`` XORs them into the served weights."""

import weakref
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch.distributed.tensor import DTensor

from halo.env import weight_sync_delta, weight_sync_delta_full_every
from halo.runtime.consensus import rank_max, reject_across_ranks
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool

# Joins a hub name, its dtype and its shape into a delta entry's name; the vLLM runtime patch splits on it.
DELTA_SEPARATOR = "#halo-xor#"
_BIT_DTYPES = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_MAX_INDEXED_NUMEL = 2**31


class _PushedShards:
    def __init__(self) -> None:
        self.bits: list[torch.Tensor] | None = None
        self.pushes = 0
        self.reconnects = 0


_pushed: "weakref.WeakKeyDictionary[torch.nn.Module, _PushedShards]" = weakref.WeakKeyDictionary()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(_BIT_DTYPES[tensor.element_size()])


def _local_shards(model: torch.nn.Module) -> list[torch.Tensor]:
    """Each parameter's local storage once, in parameter order."""
    seen: set[tuple[int, int]] = set()
    shards = []
    for param in model.parameters():
        local = (param.to_local() if isinstance(param, DTensor) else param).detach()
        key = (local.untyped_storage().data_ptr(), local.storage_offset())
        if local.numel() and key not in seen:
            seen.add(key)
            shards.append(local)
    return shards


def _sender_reconnects(sender) -> int:
    return sender.reconnects if isinstance(sender, WeightSyncPool) else 0


def _agree_delta(state: _PushedShards, sender) -> bool:
    """COLLECTIVE over the world. The first push, every ``HALO_WEIGHT_SYNC_DELTA_FULL_EVERY``-th and the first after the
    pool replaced a client or re-formed its group go full, as the servers then hold no base the trainer kept."""
    every = weight_sync_delta_full_every()
    full = (
        state.bits is None
        or (every > 0 and state.pushes % every == 0)
        or (sender is not None and _sender_reconnects(sender) != state.reconnects)
    )
    return not rank_max([int(full)])[0]


class DeltaPush:
    """COLLECTIVE at construction: agrees whether this push sends XOR deltas against the last committed push, masks the
    live shards inside :meth:`xor_shards` (restoring them on exit), and records the live shards as the next base only
    when :meth:`commit` runs after the engine update closes."""

    def __init__(self, model: torch.nn.Module, sender) -> None:
        self.active = False
        self._sender = sender
        self._state: _PushedShards | None = None
        self._shards: list[torch.Tensor] = []
        self._seen_reconnects = 0
        if not weight_sync_delta():
            return
        reject_across_ranks(
            None
            if sender is None or isinstance(sender, (WeightSyncPool, VLLMWeightSyncClient))
            else f"HALO_WEIGHT_SYNC_DELTA pushes through a vLLM client or server pool, not {type(sender).__name__}: "
            f"unset it for this trainer.",
            "delta weight sync",
            ValueError,
        )
        self._state = _pushed.setdefault(model, _PushedShards())
        self._seen_reconnects = _sender_reconnects(sender) if sender is not None else self._state.reconnects
        self.active = _agree_delta(self._state, sender)
        self._shards = _local_shards(model)

    @contextmanager
    def xor_shards(self) -> Iterator[bool]:
        """XOR the last committed bits into the live shards for a delta gather and restore them on exit."""
        if self.active:
            for shard, base in zip(self._shards, self._state.bits, strict=True):
                _bits(shard).bitwise_xor_(_bits(base))
        try:
            yield self.active
        finally:
            if self.active:
                for shard, base in zip(self._shards, self._state.bits, strict=True):
                    _bits(shard).bitwise_xor_(_bits(base))

    def commit(self) -> None:
        """Advance the saved base to the restored live shards after the engine closed the update."""
        if self._state is None:
            return
        if self._state.bits is None:
            self._state.bits = [shard.clone() for shard in self._shards]
        else:
            for shard, base in zip(self._shards, self._state.bits, strict=True):
                base.copy_(shard)
        if self._sender is not None:
            self._state.reconnects = _sender_reconnects(self._sender) if not self.active else self._seen_reconnects
        self._state.pushes += 1


@contextmanager
def delta_push(model: torch.nn.Module, sender) -> Iterator[bool]:
    """COLLECTIVE over the world: yields whether this push sends XOR deltas, during which the live shards hold their XOR
    against the last push's bits. On exit they hold their trained bits again, which a push that raised nothing commits
    as the next base. Raises on every rank when the forwarding rank's sender is neither a :class:`WeightSyncPool` nor a
    :class:`VLLMWeightSyncClient`."""
    push = DeltaPush(model, sender)
    with push.xor_shards() as delta:
        yield delta
    push.commit()


def build_delta_entry(name: str, mask: torch.Tensor) -> tuple[str, torch.Tensor] | None:
    """``(entry name, payload)`` for the XOR ``mask`` of hub tensor ``name``, ``None`` where no bit flipped. The
    ``uint8`` payload holds the flipped elements' int32 flat indices, then their XOR bits."""
    if mask.numel() >= _MAX_INDEXED_NUMEL:
        raise ValueError(
            f"{name!r} has {mask.numel()} elements, past the int32 flat index a delta entry carries: unset "
            f"HALO_WEIGHT_SYNC_DELTA for this model."
        )
    bits = _bits(mask.reshape(-1))
    index = torch.nonzero(bits).view(-1)
    if not index.numel():
        return None
    payload = torch.cat([index.to(torch.int32).view(torch.uint8), bits[index].view(torch.uint8)])
    dtype = str(mask.dtype).removeprefix("torch.")
    shape = "x".join(map(str, mask.shape))
    return f"{name}{DELTA_SEPARATOR}{dtype}{DELTA_SEPARATOR}{shape}", payload
