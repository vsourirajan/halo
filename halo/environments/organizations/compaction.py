"""Per-agent context compaction in two tiers: past three quarters of the trigger, older long tool results give way to
a sentinel; past the trigger, the older history becomes one summary between the pinned mandate and the most recent
rounds, which stay verbatim. The agent's trace keeps everything, so nothing is lost to it."""

import json
from dataclasses import dataclass, replace

from halo.config_validation import require_int
from halo.environments.episodes.messages import Message

ELIDED_TOOL_RESULT = "[Elided to save context: the full result is in your trace channel, self.]"
SUMMARY_HEADER = "[Summary of your earlier work; the full history is in your trace channel, self.]\n\n"
SUMMARY_PROMPT = (
    "Summarize the conversation below for yourself: you continue the work from this summary and the most recent "
    "exchanges alone. Keep every decision, result, open question, archive path and what each teammate is doing. "
    "Write only the summary."
)
# Tool results inside the most recent rounds, and any shorter than this, are never elided.
ELIDE_KEEP_ROUNDS = 4
_ELIDE_MIN_CHARS = 2000


@dataclass(frozen=True)
class CompactionSettings:
    """``trigger_tokens``: the context size, in the engine's tokens, that triggers a summary; ``summary_tokens`` the
    summary's cap; ``keep_tokens`` the recent context kept verbatim beside it."""

    trigger_tokens: int
    summary_tokens: int
    keep_tokens: int

    def __post_init__(self) -> None:
        owner = type(self).__name__
        require_int(
            owner,
            gt=0,
            trigger_tokens=self.trigger_tokens,
            summary_tokens=self.summary_tokens,
            keep_tokens=self.keep_tokens,
        )
        if self.keep_tokens + self.summary_tokens >= self.trigger_tokens:
            raise ValueError(
                f"{owner}: keep_tokens ({self.keep_tokens}) plus summary_tokens ({self.summary_tokens}) must stay below "
                f"trigger_tokens ({self.trigger_tokens}), or a compacted context triggers again at once"
            )

    @property
    def elide_tokens(self) -> int:
        return self.trigger_tokens * 3 // 4


def message_chars(message: Message) -> int:
    calls = json.dumps(message.tool_calls) if message.tool_calls else ""
    return len(message.content or "") + len(message.thinking or "") + len(calls)


def _rounds(messages: list[Message]) -> list[list[Message]]:
    """An assistant turn with the tool results after it, or any other message alone: a cut between rounds never parts
    a call from its result."""
    rounds: list[list[Message]] = []
    for message in messages:
        if message.role == "tool" and rounds and rounds[-1][0].role == "assistant":
            rounds[-1].append(message)
        else:
            rounds.append([message])
    return rounds


def elide_old_tool_results(context: list[Message]) -> int:
    """Replace, in place, the long tool results before the last :data:`ELIDE_KEEP_ROUNDS` rounds; how many it
    replaced."""
    rounds = _rounds(context)
    recent = sum(len(group) for group in rounds[-ELIDE_KEEP_ROUNDS:])
    elided = 0
    for index in range(len(context) - recent):
        message = context[index]
        if message.role == "tool" and len(message.content) >= _ELIDE_MIN_CHARS:
            context[index] = replace(message, content=ELIDED_TOOL_RESULT)
            elided += 1
    return elided


def split_for_summary(
    context: list[Message], keep_tokens: int, tokens_per_char: float
) -> tuple[list[Message], list[Message], list[Message]] | None:
    """``(pinned, older, kept)``: the leading system and user messages (the mandate and the task) stay pinned, whole
    rounds from the end up to ``keep_tokens`` (at least one) stay verbatim, the rest is summarized. ``None`` when
    nothing lies between the two."""
    pinned_count = 0
    for role in ("system", "user"):
        if pinned_count < len(context) and context[pinned_count].role == role:
            pinned_count += 1
    rounds = _rounds(context[pinned_count:])
    kept: list[list[Message]] = []
    budget = keep_tokens
    for group in reversed(rounds):
        cost = sum(message_chars(message) for message in group) * tokens_per_char
        if kept and cost > budget:
            break
        kept.insert(0, group)
        budget -= cost
    older = [message for group in rounds[: len(rounds) - len(kept)] for message in group]
    if not older:
        return None
    return context[:pinned_count], older, [message for group in kept for message in group]


def render_for_summary(messages: list[Message]) -> str:
    lines = []
    for message in messages:
        line = f"{message.role}: {message.content}"
        if message.tool_calls:
            line += f"\n(tool calls: {json.dumps(message.tool_calls)})"
        lines.append(line)
    return "\n\n".join(lines)
