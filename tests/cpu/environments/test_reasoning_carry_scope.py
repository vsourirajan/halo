#!/usr/bin/env python
"""``carry_reasoning_scope: all`` sends every assistant turn's reasoning back, so each turn's prompt plus what the policy
sampled is a prefix of the next turn's prompt, and the startup checks refuse a template that would defeat it: one
reading an unset ``enable_thinking`` as off, or one dropping an earlier tool turn's reasoning."""

import pytest

from halo.environments.episodes.messages import Message, engine_view
from halo.environments.registry import build_environment
from halo.environments.rollout_config import verify_template_carries_reasoning, verify_template_opens_thinking
from tests.common.effort_templates import stock_template
from tests.common.models import GEMMA4_26B_A4B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import TemplateTokenizer

HALO_GEMMA4_TEMPLATE = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
HUB_KWARGS = {"enable_thinking": True, "preserve_thinking": True}


def _call(call_id: str, table: str) -> list[dict]:
    return [{"id": call_id, "type": "function", "function": {"name": "query", "arguments": {"table": table}}}]


def _tool_loop() -> list[Message]:
    return [
        Message.user("Derive the rule. USERAAA"),
        Message.assistant("", thinking="THINKAAA list the tables.", tool_calls=_call("c1", "list")),
        Message.tool('{"tables": ["train"]}', "c1", "query"),
        Message.assistant("", thinking="THINKBBB read the train table.", tool_calls=_call("c2", "train")),
        Message.tool('{"rows": 20}', "c2", "query"),
        Message.assistant("The rule is mw < 450.", thinking="THINKCCC answer."),
    ]


def _hub() -> TemplateTokenizer:
    return TemplateTokenizer(stock_template(GEMMA4_26B_A4B))


def _halo() -> TemplateTokenizer:
    return TemplateTokenizer(HALO_GEMMA4_TEMPLATE.read_text())


TEMPLATES = {"hub": (_hub, HUB_KWARGS), "halo": (_halo, {})}


def _render(tokenizer, messages, add_generation_prompt, kwargs) -> str:
    conversation = [m.to_dict(include_thinking=True) for m in messages]
    return tokenizer.apply_chat_template(conversation, add_generation_prompt=add_generation_prompt, **kwargs)


def _turns(tokenizer, kwargs, env) -> list[tuple[str, str]]:
    """Per assistant turn: the engine's prompt, and the text the policy sampled after it (its render with the turn's
    own reasoning, past that prompt)."""
    messages = _tool_loop()
    turns = []
    for k, message in enumerate(messages):
        if message.role != "assistant":
            continue
        view = env.observation_view(messages[:k])
        prompt = _render(tokenizer, view, True, kwargs)
        with_turn = _render(tokenizer, [*view, message], False, kwargs)
        assert with_turn.startswith(prompt), "the turn's own render does not extend its prompt"
        turns.append((prompt, with_turn[len(prompt) :]))
    return turns


def test_engine_view_carries_the_reasoning_its_scope_names():
    messages = _tool_loop()

    def kept(carry, scope):
        return [m.thinking for m in engine_view(messages, carry, scope) if m.role == "assistant"]

    assert kept(False, "last") == kept(False, "all") == [None, None, None]
    assert kept(True, "last") == [None, None, "THINKCCC answer."]
    assert kept(True, "all") == [m.thinking for m in messages if m.role == "assistant"]


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_every_prompt_extends_the_last_prompt_and_its_sampled_turn_under_scope_all(template):
    make, kwargs = TEMPLATES[template]
    tokenizer = make()
    env = build_environment("native_math", {"carry_reasoning": True, "carry_reasoning_scope": "all"})
    turns = _turns(tokenizer, kwargs, env)
    for (prompt, sampled), (next_prompt, _) in zip(turns, turns[1:], strict=False):
        assert next_prompt.startswith(prompt + sampled), "a later prompt rewrote an earlier turn"


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_carrying_only_the_last_turn_rewrites_history(template):
    """The control: the default scope strips an earlier turn's reasoning, so the prefix property above is the scope's."""
    make, kwargs = TEMPLATES[template]
    env = build_environment("native_math", {"carry_reasoning": True})
    turns = _turns(make(), kwargs, env)
    (first_prompt, first_sampled), _, (last_prompt, _) = turns
    assert not last_prompt.startswith(first_prompt + first_sampled)
    assert "THINKAAA" not in last_prompt


@pytest.mark.parametrize(
    ("settings", "refusal"),
    [
        ({"carry_reasoning_scope": "all"}, "carry_reasoning_scope='all' with carry_reasoning: false"),
        ({"carry_reasoning": True, "carry_reasoning_scope": "every"}, "must be one of"),
    ],
    ids=["scope-without-carry", "unknown-scope"],
)
def test_environment_refuses_a_scope_it_cannot_honour(settings, refusal):
    with pytest.raises(ValueError, match=refusal):
        build_environment("native_math", settings)


def test_a_template_reading_the_unset_switch_as_off_is_refused_on_a_thinking_run():
    hub = _hub()
    with pytest.raises(ValueError, match="Add enable_thinking: true"):
        verify_template_opens_thinking(hub, {"preserve_thinking": True})
    verify_template_opens_thinking(hub, HUB_KWARGS)
    verify_template_opens_thinking(_halo(), {})


def test_scope_all_needs_the_reasoning_of_a_tool_turn_a_nudge_followed():
    """The hub template drops reasoning before the last user message unless ``preserve_thinking`` keeps a tool turn's."""
    hub = _hub()
    verify_template_carries_reasoning(hub, {"enable_thinking": True})
    with pytest.raises(ValueError, match="carry_reasoning_scope: all"):
        verify_template_carries_reasoning(hub, {"enable_thinking": True}, "all")
    verify_template_carries_reasoning(hub, HUB_KWARGS, "all")
    verify_template_carries_reasoning(_halo(), {}, "all")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
