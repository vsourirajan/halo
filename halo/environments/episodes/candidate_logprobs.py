"""The rollout engine's candidate log-probs per generated token, as the two arrays score centering and the sampler-cut
replay train on, parsed from SGLang's or the toolkit vLLM image's flat base64 arrays."""

import base64
import math
from typing import Any, NamedTuple

import numpy as np

# An unused candidate slot: no token id, and a probability of zero.
NO_CANDIDATE_ID = -1
NO_CANDIDATE_LOGP = -math.inf
# SGLang clamps a log-prob of -inf to the float32 minimum; anything below this reads as probability zero.
_ZERO_PROBABILITY_BELOW = -1e3


class CandidateLogprobs(NamedTuple):
    """``ids`` int32 and ``logps`` float32, both ``[tokens, K]``: slot ``j`` of row ``i`` is a candidate at the ``i``-th
    generated token, unused slots :data:`NO_CANDIDATE_ID` and :data:`NO_CANDIDATE_LOGP`."""

    ids: np.ndarray
    logps: np.ndarray


def _decode_flat_array(meta_info: dict[str, Any], name: str, dtype: str) -> np.ndarray | None:
    """The base64 little-endian array SGLang's chat route sends by default; ``None`` when absent or of another width."""
    raw = meta_info.get(f"output_top_logprobs_{name}_flat_b64")
    if not isinstance(raw, str) or meta_info.get(f"output_top_logprobs_{name}_flat_b64_dtype", dtype) != dtype:
        return None
    return np.frombuffer(base64.b64decode(raw), dtype=np.dtype(dtype).newbyteorder("<"))


def parse_sglang_candidates(meta_info: dict[str, Any], tokens: int, k: int) -> CandidateLogprobs | None:
    """From a chat reply's ``meta_info`` under ``return_flat_raw_output_top_logprobs``: ``[rows, width]`` arrays covering
    the positions after ``output_top_logprobs_null_prefix`` unfilled leading ones. Each row holds the engine's top
    ``width`` of the full vocabulary, cut at ``k`` or padded to it. ``None`` when the fields are absent or do not cover
    ``tokens`` positions."""
    shape = meta_info.get("output_top_logprobs_shape")
    ids = _decode_flat_array(meta_info, "idx", "int32")
    logps = _decode_flat_array(meta_info, "val", "float32")
    if shape is None or ids is None or logps is None:
        return None
    rows, width = shape
    prefix = int(meta_info.get("output_top_logprobs_null_prefix") or 0)
    if prefix + rows != tokens or ids.size != rows * width or logps.size != rows * width:
        return None
    out = CandidateLogprobs(
        np.full((tokens, k), NO_CANDIDATE_ID, dtype=np.int32),
        np.full((tokens, k), NO_CANDIDATE_LOGP, dtype=np.float32),
    )
    kept = min(k, width)
    out.ids[prefix:, :kept] = ids.reshape(rows, width)[:, :kept]
    out.logps[prefix:, :kept] = logps.reshape(rows, width)[:, :kept]
    out.logps[out.logps < _ZERO_PROBABILITY_BELOW] = NO_CANDIDATE_LOGP
    return out


def parse_vllm_candidates(flat: Any, tokens: int, k: int) -> CandidateLogprobs | None:
    """From a chat choice's ``flat_top_logprobs`` under ``return_flat_top_logprobs`` (the toolkit image's patch):
    ``{"ids", "logprobs"}`` base64 little-endian int32 and float32 ``shape`` ``[tokens, width]``, cut at ``k`` or padded
    to it. ``None`` when absent, malformed, or not covering ``tokens`` positions."""
    if not isinstance(flat, dict) or not isinstance(flat.get("ids"), str) or not isinstance(flat.get("logprobs"), str):
        return None
    shape = flat.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2 and shape[0] == tokens):
        return None
    width = int(shape[1])
    ids = np.frombuffer(base64.b64decode(flat["ids"]), dtype="<i4")
    logps = np.frombuffer(base64.b64decode(flat["logprobs"]), dtype="<f4")
    if ids.size != tokens * width or logps.size != tokens * width:
        return None
    out = CandidateLogprobs(
        np.full((tokens, k), NO_CANDIDATE_ID, dtype=np.int32),
        np.full((tokens, k), NO_CANDIDATE_LOGP, dtype=np.float32),
    )
    kept = min(k, width)
    out.ids[:, :kept] = ids.reshape(tokens, width)[:, :kept]
    out.logps[:, :kept] = logps.reshape(tokens, width)[:, :kept]
    # vLLM's processed log-probs carry -inf at every token the sampler's cut removed: no id is left on such a slot.
    removed = out.logps < _ZERO_PROBABILITY_BELOW
    out.logps[removed] = NO_CANDIDATE_LOGP
    out.ids[removed] = NO_CANDIDATE_ID
    return out
