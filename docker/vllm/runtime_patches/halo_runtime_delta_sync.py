"""Apply the XOR deltas a Halo delta weight sync (``HALO_WEIGHT_SYNC_DELTA``) pushes, in place. An update whose chunks
carry ``#halo-xor#`` entries skips the layerwise reload, and each entry's flipped bits are XORed into the parameters the
model's own loader writes that hub tensor into: the first entry per hub tensor runs the loader with ``copy_`` swapped for
an XOR and keeps each write as a strided view, later ones replay the views. A full update drops the views, as a layerwise
reload may move storage, and a server takes no delta before its first full update."""

import logging
import math
from functools import partial

import torch

logger = logging.getLogger(__name__)

_SEPARATOR = "#halo-xor#"
_BIT_DTYPES = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _record_writes(model, name: str, mask: torch.Tensor, storages: set[int]) -> list[tuple]:
    """Runs the loader of ``name`` with each ``copy_`` an XOR of a view of ``mask`` into a parameter; returns each write
    as ``(destination bits, size, stride, offset)`` into ``mask``. Any other write into a parameter raises."""
    bit_dtype = _BIT_DTYPES[mask.element_size()]
    mask_storage = mask.untyped_storage().data_ptr()
    stock_copy, stock_setitem = torch.Tensor.copy_, torch.Tensor.__setitem__
    refusal = (
        f"The loader of {name!r} writes other than a same-dtype copy of the pushed tensor into a parameter, so no "
        f"delta applies in place: unset HALO_WEIGHT_SYNC_DELTA on the trainer."
    )
    writes = []

    def xor_copy_(destination, source, non_blocking=False):
        if (
            source.untyped_storage().data_ptr() != mask_storage
            or source.dtype != destination.dtype
            or source.shape != destination.shape
            or destination.untyped_storage().data_ptr() not in storages
        ):
            raise NotImplementedError(refusal)
        bits = destination.view(bit_dtype)
        bits.bitwise_xor_(source.view(bit_dtype))
        writes.append((bits, tuple(source.size()), tuple(source.stride()), source.storage_offset()))
        return destination

    def guarded_setitem(destination, index, value):
        if destination.untyped_storage().data_ptr() in storages:
            raise NotImplementedError(refusal)
        return stock_setitem(destination, index, value)

    torch.Tensor.copy_, torch.Tensor.__setitem__ = xor_copy_, guarded_setitem
    try:
        model.load_weights([(name, mask)])
    finally:
        torch.Tensor.copy_, torch.Tensor.__setitem__ = stock_copy, stock_setitem
    return writes


def _apply_entries(engine, entries: list[tuple[str, torch.Tensor]]) -> None:
    storages = None
    for entry, payload in entries:
        name, dtype_name, shape_text = entry.split(_SEPARATOR)
        dtype = getattr(torch, dtype_name)
        shape = tuple(int(size) for size in shape_text.split("x")) if shape_text else ()
        bit_dtype = _BIT_DTYPES[dtype.itemsize]
        count = payload.numel() // (4 + dtype.itemsize)
        mask = torch.zeros(math.prod(shape), dtype=bit_dtype, device=payload.device)
        mask[payload[: 4 * count].clone().view(torch.int32).long()] = payload[4 * count :].clone().view(bit_dtype)
        writes = engine._halo_delta_writes.get(name)
        if writes is None:
            storages = storages or {param.untyped_storage().data_ptr() for param in engine.model.parameters()}
            engine._halo_delta_writes[name] = _record_writes(
                engine.model, name, mask.view(dtype).view(shape), storages
            )
            continue
        for bits, size, stride, offset in writes:
            bits.bitwise_xor_(mask.as_strided(size, stride, offset))


def apply() -> None:
    from vllm.distributed.weight_transfer import nccl_engine  # noqa: PLC0415 — vLLM-only lazy import
    from vllm.model_executor.model_loader.mtp_validation import (  # noqa: PLC0415 — vLLM-only lazy import
        disable_mtp_completeness_check,
    )

    engine_cls = nccl_engine.NCCLWeightTransferEngine
    stock_start, stock_finish = engine_cls.start_weight_update, engine_cls.finish_weight_update
    stock_receive = engine_cls.receive_weights

    def start_weight_update(self) -> None:
        self._halo_session = "pending"

    def receive_weights(self, update_info) -> None:
        session = getattr(self, "_halo_session", None)
        is_delta = [_SEPARATOR in name for name in update_info.names]
        if not any(is_delta):
            if session == "delta":
                raise RuntimeError("A full weight-update chunk arrived inside a delta update.")
            if session == "pending":
                stock_start(self)
                self._halo_session = "full"
            self._halo_delta_writes = {}
            return stock_receive(self, update_info)
        if not all(is_delta) or session == "full":
            raise RuntimeError("A weight update mixed delta and full chunks.")
        if not self.packed:
            raise RuntimeError("A delta weight update needs the packed transfer the Halo vLLM client forms.")
        if not getattr(self, "_halo_has_base", False):
            raise RuntimeError("A delta weight update reached a server with no full update since it started.")
        self._halo_session = "delta"
        layout = zip(update_info.names, update_info.dtype_names, update_info.shapes, strict=True)
        with disable_mtp_completeness_check():
            nccl_engine.packed_nccl_broadcast_consumer(
                iterator=((name, (shape, getattr(torch, dtype))) for name, dtype, shape in layout),
                group=self.model_update_group,
                src=0,
                post_unpack_func=partial(_apply_entries, self),
                buffer_size_bytes=self.packed_buffer_size_bytes,
                num_buffers=self.packed_num_buffers,
                device=self.device,
            )

    def finish_weight_update(self) -> None:
        session, self._halo_session = getattr(self, "_halo_session", None), None
        if session in (None, "full"):
            stock_finish(self)
            self._halo_has_base = True

    engine_cls.start_weight_update = start_weight_update
    engine_cls.receive_weights = receive_weights
    engine_cls.finish_weight_update = finish_weight_update
    logger.info("Halo in-place delta weight updates applied")
