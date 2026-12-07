"""A rollout-engine stand-in for organization episodes: each agent's scripted policy picks its next turn from the
conversation its request carries, rendered by a prefix-monotone template so a turn's own ids extend its prompt."""

import asyncio
import dataclasses
import itertools
import json
import re
from collections.abc import Callable
from typing import Any

from halo.environments.organizations.compaction import SUMMARY_PROMPT
from halo.environments.rollouts.episode_loop import TurnGeneration
from halo.inference.response import FINISH_REASON_LENGTH

ROLE_IDS = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
END_ID = 5
_SPECIALIST = re.compile(r"You are ([a-z][a-z0-9_-]*), a specialist")
_call_ids = itertools.count()


@dataclasses.dataclass(frozen=True)
class Turn:
    """What a policy samples: ``tokens`` is the reply's reported length, which the derived clock charges."""

    text: str = ""
    calls: tuple[dict[str, Any], ...] = ()
    tokens: int = 10
    reasoning: str = ""


@dataclasses.dataclass(frozen=True)
class Request:
    agent: str
    max_tokens: int
    tools: list[str]
    messages: list[dict[str, Any]]


def text_ids(text: str) -> list[int]:
    return [100 + ord(char) % 900 for char in text]


def turn_ids(content: str, calls: list[dict[str, Any]] | None) -> list[int]:
    return text_ids(content + (json.dumps(calls) if calls else ""))


def render(messages: list[dict[str, Any]]) -> list[int]:
    """Each message as its role id, its ids and an end id; the prompt ends on the assistant's role id, so a reply's
    ids extend it exactly."""
    ids: list[int] = []
    for message in messages:
        ids += [ROLE_IDS[message["role"]], *turn_ids(message["content"], message.get("tool_calls")), END_ID]
    return [*ids, ROLE_IDS["assistant"]]


def call(tool: str, /, **arguments: Any) -> dict[str, Any]:
    return {
        "id": f"call_{next(_call_ids)}",
        "type": "function",
        "function": {"name": tool, "arguments": json.dumps(arguments)},
    }


def agent_of(messages: list[dict[str, Any]]) -> str:
    system = messages[0]["content"]
    if system == SUMMARY_PROMPT:
        return "summary"
    match = _SPECIALIST.search(system)
    return match.group(1) if match else "ceo"


def read_so_far(messages: list[dict[str, Any]]) -> str:
    """What the agent has read: its task, its deliveries and its tool results."""
    return "\n".join(message["content"] for message in messages if message["role"] in ("user", "tool"))


def has_acted(messages: list[dict[str, Any]]) -> bool:
    return any(message["role"] == "assistant" for message in messages)


class ScriptedEngine:
    """Each policy maps an agent's conversation to its :class:`Turn`, or raises as a failed request would; a reply
    longer than its request's cap comes back cut at the cap, its calls unparsed. Every answered request is recorded.
    A turn's sampled ids are its reasoning's, then its message's."""

    def __init__(self, **policies: Callable[[list[dict[str, Any]]], Turn]):
        self.policies = policies
        self.requests: list[Request] = []

    async def __call__(self, messages, config, effort, tools=None) -> TurnGeneration:
        # A real engine answers concurrent requests interleaved, so every teammate gets a turn in between.
        await asyncio.sleep(0)
        agent = agent_of(messages)
        turn = self.policies[agent](messages)
        names = sorted(tool["function"]["name"] for tool in tools or [])
        self.requests.append(Request(agent, config.max_tokens, names, messages))
        cut = turn.tokens > config.max_tokens
        calls = [] if cut else list(turn.calls)
        return TurnGeneration(
            text=turn.text,
            tool_calls=calls,
            reasoning=turn.reasoning,
            tokens=min(turn.tokens, config.max_tokens),
            finish_reason=FINISH_REASON_LENGTH if cut else "stop",
            token_ids=text_ids(turn.reasoning) + turn_ids(turn.text, calls),
            prompt_token_ids=render(messages),
        )
