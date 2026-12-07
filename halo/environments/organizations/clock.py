"""Derived latency: each agent's clock, advanced by its own calls and tool time and moved forward by the messages it
receives, so an episode's latency is its longest chain of dependent work, whatever load the engines served under."""

from collections.abc import Sequence
from dataclasses import dataclass

from halo.config_validation import require_finite


@dataclass(frozen=True)
class LatencyRates:
    """The reference throughput a model call is charged at, in tokens per second."""

    prefill_tokens_per_second: float
    decode_tokens_per_second: float

    def __post_init__(self) -> None:
        require_finite(
            type(self).__name__,
            gt=0,
            prefill_tokens_per_second=self.prefill_tokens_per_second,
            decode_tokens_per_second=self.decode_tokens_per_second,
        )

    def call_seconds(self, new_prompt_tokens: int, output_tokens: int) -> float:
        return new_prompt_tokens / self.prefill_tokens_per_second + output_tokens / self.decode_tokens_per_second

    def decodable_tokens(self, seconds: float) -> int:
        """The output tokens a call decodes within ``seconds``."""
        return int(max(seconds, 0.0) * self.decode_tokens_per_second)


def new_prompt_tokens(window: Sequence[int], prompt: Sequence[int]) -> int:
    """The prompt tokens past the longest prefix ``prompt`` shares with the agent's prefilled ``window``: a context the
    engine already holds is charged once, and one rewritten since (old tool results elided, reasoning dropped from the
    view) is charged again from where it differs."""
    shared = 0
    for held, sent in zip(window, prompt, strict=False):
        if held != sent:
            break
        shared += 1
    return len(prompt) - shared


@dataclass
class AgentClock:
    """``seconds`` of derived time and ``critical_tokens``, the output tokens on the chain of calls and messages that
    set it; work delegated to agents running in parallel adds to their clocks, not to this chain."""

    seconds: float = 0.0
    critical_tokens: int = 0

    def advance(self, seconds: float, output_tokens: int = 0) -> None:
        self.seconds += seconds
        self.critical_tokens += output_tokens

    def catch_up(self, sender: "AgentClock") -> None:
        """A hire starts at its hirer's clock, and a delivery moves the reader to the sender's clock at sending where
        that is later: waiting itself is free."""
        if sender.seconds > self.seconds:
            self.seconds, self.critical_tokens = sender.seconds, sender.critical_tokens

    def snapshot(self) -> "AgentClock":
        return AgentClock(self.seconds, self.critical_tokens)
