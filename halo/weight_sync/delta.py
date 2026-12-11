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


def _agree_delta(state: _PushedShards, sender: WeightSyncPool | None) -> bool:
    """COLLECTIVE over the world. The first push, every ``HALO_WEIGHT_SYNC_DELTA_FULL_EVERY``-th and the first after the
    pool replaced a client or re-formed its group go full, as the servers then hold no base the trainer kept."""
    every = weight_sync_delta_full_every()
    full = (
        state.bits is None
        or (every > 0 and state.pushes % every == 0)
        or (sender is not None and sender.reconnects != state.reconnects)
    )
    return not rank_max([int(full)])[0]


@contextmanager
def delta_push(model: torch.nn.Module, sender) -> Iterator[bool]:
    """COLLECTIVE over the world: yields whether this push sends XOR deltas, during which the live shards hold their XOR
    against the last push's bits. On exit they hold their trained bits again, which a push that raised nothing commits
    as the next base. Raises on every rank when the forwarding rank's sender is not a :class:`WeightSyncPool`."""
    if not weight_sync_delta():
        yield False
        return
    reject_across_ranks(
        None
        if sender is None or isinstance(sender, WeightSyncPool)
        else f"HALO_WEIGHT_SYNC_DELTA pushes through the async trainer's server pool, not {type(sender).__name__}: "
        f"unset it for this trainer.",
        "delta weight sync",
        ValueError,
    )
    state = _pushed.setdefault(model, _PushedShards())
    seen_reconnects = sender.reconnects if sender is not None else state.reconnects
    delta = _agree_delta(state, sender)
    shards = _local_shards(model)
    if delta:
        for shard, base in zip(shards, state.bits, strict=True):
            _bits(shard).bitwise_xor_(_bits(base))
    try:
        yield delta
    finally:
        if delta:
            for shard, base in zip(shards, state.bits, strict=True):
                _bits(shard).bitwise_xor_(_bits(base))
    if state.bits is None:
        state.bits = [shard.clone() for shard in shards]
    else:
        for shard, base in zip(shards, state.bits, strict=True):
            base.copy_(shard)
    if sender is not None:
        state.reconnects = sender.reconnects if not delta else seen_reconnects
    state.pushes += 1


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
