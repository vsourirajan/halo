#!/usr/bin/env python
"""``TokenCarry`` names the previous turn's ids only for a request that sends that turn's messages unchanged, then its
reply, then more; ``build_payload`` sends them; ``rollout_token_carry`` needs the capture and the vLLM backend."""

import pytest

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload
from halo.environments.rollouts.token_carry import PREFIX_FIELD, TokenCarry

USER = {"role": "user", "content": "List the tables."}
REPLY = {"role": "assistant", "content": "", "reasoning_content": "List them first.", "thinking": "List them first."}
TOOL = {"role": "tool", "tool_call_id": "c1", "content": '{"tables": ["train"]}'}


def _carried() -> TokenCarry:
    carry = TokenCarry()
    carry.record([USER], [2, 7], [30, 31, 50])
    return carry


def test_a_request_extending_the_last_one_carries_its_prompt_and_sampled_ids():
    assert _carried().prefix_for([USER, REPLY, TOOL]) == [2, 7, 30, 31, 50]


def test_a_view_dropping_the_reply_s_reasoning_still_carries():
    """The carried ids hold the reasoning the view dropped, which is what the server prompts with."""
    stripped = {key: value for key, value in REPLY.items() if key not in ("reasoning_content", "thinking")}
    assert _carried().prefix_for([USER, stripped, TOOL]) == [2, 7, 30, 31, 50]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "Summarized: list the tables."}, REPLY, TOOL],
        [USER, TOOL],
        [USER],
    ],
    ids=["rewritten-history", "no-reply-next", "nothing-appended"],
)
def test_a_request_that_does_not_extend_the_last_one_carries_nothing(messages):
    assert _carried().prefix_for(messages) is None


def test_a_turn_without_captured_ids_resets_the_carry():
    carry = _carried()
    carry.record([USER, REPLY, TOOL], None, [40])
    assert carry.prefix_for([USER, REPLY, TOOL, REPLY, TOOL]) is None
    assert TokenCarry().prefix_for([USER, REPLY, TOOL]) is None


def test_the_payload_names_the_prefix_only_when_there_is_one():
    config = RolloutConfig(max_tokens=128)
    assert build_payload([USER], config, prefix_token_ids=[2, 7])[PREFIX_FIELD] == [2, 7]
    assert PREFIX_FIELD not in build_payload([USER], config)


@pytest.mark.parametrize(
    "settings", [{"rollout_backend": "sglang"}, {"train_on_sampled_tokens": False}], ids=["sglang", "no-capture"]
)
def test_token_carry_needs_the_capture_and_the_vllm_backend(settings):
    with pytest.raises(ValueError, match="rollout_token_carry: true"):
        AsyncRolloutConfig(rollout_token_carry=True, **settings)
    assert AsyncRolloutConfig(rollout_token_carry=True).get_rollout_config().token_carry


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
