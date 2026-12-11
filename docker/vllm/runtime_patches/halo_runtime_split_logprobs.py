"""Model Runner V2's sampled-token log-prob and rank from one split pass over the logits: each row's chunks reduce max,
sum of exponentials and the count at or above the sampled logit, and one program per row combines them. Rows asking for
``logprob_token_ids``, the logits modes, and every row under ``HALO_VLLM_SPLIT_LOGPROBS=0`` keep the stock path."""

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CHUNK = 2048
_WARPS = 8
_OFF = {"0", "false", "no", "off"}


@triton.jit
def _chunk_stats_kernel(
    max_ptr, sum_ptr, count_ptr, logits_ptr, logits_stride, sampled_ptr, vocab_size, num_chunks, CHUNK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    row_ptr = logits_ptr + row * logits_stride
    sampled = tl.load(row_ptr + tl.load(sampled_ptr + row)).to(tl.float32)
    idx = chunk * CHUNK + tl.arange(0, CHUNK)
    values = tl.load(row_ptr + idx, mask=idx < vocab_size, other=float("-inf")).to(tl.float32)
    chunk_max = tl.max(values)
    # A chunk a sampling filter masked whole is all -inf, and exp(-inf - -inf) would be NaN.
    pivot = tl.where(chunk_max == float("-inf"), 0.0, chunk_max)
    out = row * num_chunks + chunk
    tl.store(max_ptr + out, chunk_max)
    tl.store(sum_ptr + out, tl.sum(tl.exp(values - pivot)))
    tl.store(count_ptr + out, tl.sum((values >= sampled).to(tl.int32)))


@triton.jit
def _combine_kernel(
    logprobs_ptr,
    ranks_ptr,
    max_ptr,
    sum_ptr,
    count_ptr,
    logits_ptr,
    logits_stride,
    ids_ptr,
    ids_stride,
    num_ids,
    num_chunks,
    CHUNKS: tl.constexpr,
    IDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CHUNKS)
    valid = lane < num_chunks
    maxes = tl.load(max_ptr + row * num_chunks + lane, mask=valid, other=float("-inf"))
    sums = tl.load(sum_ptr + row * num_chunks + lane, mask=valid, other=0.0)
    counts = tl.load(count_ptr + row * num_chunks + lane, mask=valid, other=0)
    row_max = tl.max(maxes)
    pivots = tl.where(maxes == float("-inf"), 0.0, maxes)
    log_sum = tl.log(tl.sum(tl.where(maxes == float("-inf"), 0.0, sums * tl.exp(pivots - row_max))))
    tl.store(ranks_ptr + row, tl.sum(counts).to(tl.int64))
    for j in range(0, num_ids, IDS):
        col = j + tl.arange(0, IDS)
        mask = col < num_ids
        ids = tl.load(ids_ptr + row * ids_stride + col, mask=mask, other=0)
        values = tl.load(logits_ptr + row * logits_stride + ids, mask=mask).to(tl.float32)
        tl.store(logprobs_ptr + row * num_ids + col, values - row_max - log_sum, mask=mask)


def split_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor, sampled: torch.Tensor, max_ids_block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(log-probs at token_ids [rows, k] fp32, rank of sampled [rows] int64)``, the stock kernels' values up to fp32
    summation order."""
    rows, vocab_size = logits.shape
    num_chunks = triton.cdiv(vocab_size, _CHUNK)
    maxes = logits.new_empty((rows, num_chunks), dtype=torch.float32)
    sums = torch.empty_like(maxes)
    counts = logits.new_empty((rows, num_chunks), dtype=torch.int32)
    _chunk_stats_kernel[(rows, num_chunks)](
        maxes,
        sums,
        counts,
        logits,
        logits.stride(0),
        sampled.contiguous(),
        vocab_size,
        num_chunks,
        CHUNK=_CHUNK,
        num_warps=_WARPS,
    )
    token_ids = token_ids.to(torch.int64).contiguous()
    num_ids = token_ids.shape[1]
    logprobs = logits.new_empty((rows, num_ids), dtype=torch.float32)
    ranks = logits.new_empty(rows, dtype=torch.int64)
    _combine_kernel[(rows,)](
        logprobs,
        ranks,
        maxes,
        sums,
        counts,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        num_ids,
        num_chunks,
        CHUNKS=triton.next_power_of_2(num_chunks),
        IDS=min(triton.next_power_of_2(num_ids), max_ids_block),
    )
    return logprobs, ranks


def apply() -> None:
    if os.environ.get("HALO_VLLM_SPLIT_LOGPROBS", "1").strip().lower() in _OFF:
        return
    from vllm.v1.outputs import LogprobsTensors  # noqa: PLC0415 — vLLM-only lazy import
    from vllm.v1.worker.gpu.sample import logprob  # noqa: PLC0415 — vLLM-only lazy import

    stock = logprob.compute_topk_scores

    def compute_topk_scores(logits, num_logprobs, sampled_token_ids, cu_num_logits=None, **kwargs):
        if kwargs.get("logits_mode") or kwargs.get("max_per_req_token_ids") or logits.stride(-1) != 1:
            return stock(logits, num_logprobs, sampled_token_ids, cu_num_logits, **kwargs)
        token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            token_ids = torch.cat((token_ids, torch.topk(logits, num_logprobs, dim=-1).indices), dim=1)
        scores, ranks = split_token_logprobs(logits, token_ids, sampled_token_ids, logprob._MAX_TOPK_BLOCK)
        is_tensor = isinstance(cu_num_logits, torch.Tensor)
        return LogprobsTensors(
            logprob_token_ids=token_ids,
            logprobs=scores,
            selected_token_ranks=ranks,
            cu_num_generated_tokens=None if is_tensor else cu_num_logits,
            cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
        )

    logprob.compute_topk_scores = compute_topk_scores
    logger.info("Halo split-vocabulary sampled log-probs applied")
