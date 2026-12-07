"""The loss masks of organization rollouts: a tandem repeat in an agent's sampled tokens masks that agent, and a tool
call written into a turn's reasoning masks the turn."""

from collections.abc import Sequence

import numpy as np

from halo.environments.episodes.messages import Message

# A unit of at most this many tokens repeated at least this often over at least this many tokens is a decoding loop.
TANDEM_MAX_UNIT = 32
TANDEM_MIN_REPEATS = 20
TANDEM_MIN_SPAN = 300


def _longest_true_run(flags: np.ndarray) -> int:
    if not flags.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[::2]).max())


def has_tandem_repeat(token_ids: Sequence[int]) -> bool:
    """Whether a unit of at most :data:`TANDEM_MAX_UNIT` tokens repeats :data:`TANDEM_MIN_REPEATS` times or more,
    back to back, over :data:`TANDEM_MIN_SPAN` tokens or more."""
    ids = np.asarray(token_ids, dtype=np.int64)
    for unit in range(1, min(TANDEM_MAX_UNIT, len(ids) - 1) + 1):
        # A run of r positions matching the token one unit back is a periodic stretch of r + unit tokens.
        span = _longest_true_run(ids[unit:] == ids[:-unit]) + unit
        if span >= max(TANDEM_MIN_SPAN, TANDEM_MIN_REPEATS * unit):
            return True
    return False


def holds_misplaced_call(message: Message, markers: Sequence[str]) -> bool:
    """Whether the turn's reasoning carries one of ``markers``, the text a tool call opens with in this model's
    template: a call written there is never run."""
    return bool(message.thinking) and any(marker in message.thinking for marker in markers)


def mask_turn(message: Message) -> int:
    """Take the turn out of the loss and return its sampled token count: the trainer builds no row for a turn whose
    sampled ids are empty, and an empty capture is a zero-token turn, never a missing one."""
    tokens = len(message.token_ids or ())
    message.token_ids = []
    message.token_logprobs = None
    message.candidates = None
    message.routing_mask = None
    message.routing_prompt_tokens = None
    message.sampler_replay_key = None
    message.sampler_replay_prompt_tokens = None
    message.prompt_token_ids = None
    return tokens
