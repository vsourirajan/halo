"""Token-in-token-out across a conversation's turns: the ids a request names as the prefix its prompt continues.

A server running the ``halo_runtime_token_carry`` patch prompts such a request with those ids followed by the chat
template's render of only what the conversation appended since, so no turn re-tokenizes the history it extends."""

from collections.abc import Sequence
from typing import Any

from halo.environments.episodes.messages import REASONING_KEYS

TOKEN_CARRY_PATCH = "halo_runtime_token_carry"
PREFIX_FIELD = "halo_prefix_token_ids"


def _visible(message: dict[str, Any]) -> dict[str, Any]:
    """A message's conversation content: its reasoning is what a view may drop, which the carried ids keep."""
    return {key: value for key, value in message.items() if key not in REASONING_KEYS}


class TokenCarry:
    """One conversation's last request and the ids its reply ended on. The next request carries them only when it
    sends that request's messages unchanged, then the reply, then whatever came after: a view that rewrote any earlier
    message (compaction, a trimmed observation) gets the template's render instead."""

    def __init__(self) -> None:
        self._sent: list[dict[str, Any]] | None = None
        self._ids: list[int] | None = None

    def prefix_for(self, messages: Sequence[dict[str, Any]]) -> list[int] | None:
        sent = self._sent
        if sent is None or self._ids is None or len(messages) <= len(sent):
            return None
        if messages[len(sent)].get("role") != "assistant":
            return None
        if any(_visible(new) != old for new, old in zip(messages, sent, strict=False)):
            return None
        return self._ids

    def record(
        self, messages: Sequence[dict[str, Any]], prompt_token_ids: list[int] | None, token_ids: list[int] | None
    ) -> None:
        """After a turn: the engine's prompt ids and the ids it sampled, or a reset where either is missing."""
        if not prompt_token_ids or token_ids is None:
            self._sent = self._ids = None
            return
        self._sent = [_visible(message) for message in messages]
        self._ids = [*prompt_token_ids, *token_ids]
