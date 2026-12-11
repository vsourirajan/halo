#!/usr/bin/env python
"""``halo_runtime_token_carry``'s splice: a turn's prompt is the previous prompt and the ids the model sampled,
verbatim, then only the template's render of what the conversation appended, tokenized alone; any render it cannot
anchor keeps the template's. The real Gemma 4 hub template (cached only) carries the end-to-end case, on a turn whose
sampled ids its own render would rewrite."""

import json
import sys

import pytest

from halo.environments.rollouts.token_carry import PREFIX_FIELD, TOKEN_CARRY_PATCH
from tests.common.effort_templates import stock_template
from tests.common.models import GEMMA4_26B_A4B
from tests.common.repo import load_script_module
from tests.common.tokenizers import try_cached_tokenizer

carry = load_script_module("docker/vllm/runtime_patches/halo_runtime_token_carry.py")

STOP = "|"
STOPS = frozenset({ord(STOP)})


def enc(text: str) -> list[int]:
    return [ord(c) for c in text]


def splice(model: str, opening: str, closed: str, full: str, full_ids: list[int] | None = None):
    full_ids = enc(full) if full_ids is None else full_ids
    return carry.splice_prompt(enc(model), enc(opening), closed, full, full_ids, STOPS, (STOP,), enc)


def test_the_client_and_server_spell_the_field_and_patch_alike():
    assert carry.PREFIX_FIELD == PREFIX_FIELD
    saved_meta = list(sys.meta_path)
    try:
        site = load_script_module("docker/vllm/runtime_patches/sitecustomize.py")
        targets = {target for target, names in site._RUNTIME_PATCHES.items() if TOKEN_CARRY_PATCH in names}
    finally:
        sys.meta_path[:] = saved_meta
    assert targets == {
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.renderers.online_renderer",
        "vllm.renderers.hf",
    }


def test_a_closed_turn_keeps_the_model_ids_and_takes_the_template_tail():
    spliced, outcome = splice("OPxy|", "OP", "OPab|", "OPab|TT>")
    assert outcome == "spliced"
    assert spliced == enc("OPxy") + enc("|TT>")


def test_a_turn_cut_before_its_stop_takes_the_template_close():
    """A length-cut turn sampled no stop; the template's close follows the model's partial ids."""
    spliced, outcome = splice("OPxy", "OP", "OPab|", "OPab|TT>")
    assert outcome == "spliced"
    assert spliced == enc("OPxy") + enc("|TT>")


@pytest.mark.parametrize(
    ("model", "closed", "full", "full_ids", "reason"),
    [
        ("", "OPab|", "OPab|T>", None, "empty prefix"),
        ("QPab|", "OPab|", "OPab|T>", None, "do not open like"),
        ("OP", "OPab|", "OPab|T>", None, "do not open like"),
        ("OPxy|", "OPab|", "OPac|T>", None, "not prefix-stable"),
        ("OPxy|", "OPab|", "OPab|", None, "not prefix-stable"),
        ("OPxy|", "OPab", "OPabT>", None, "no stop token"),
        ("OPxy|", "OP|ab", "OP|abT>", None, "does not close"),
        ("OPxy|", "OPab|", "OPab|T>", enc("OPab|") + [9, 9], "does not tokenize alone"),
    ],
    ids=[
        "empty",
        "other-conversation",
        "only-the-opening",
        "renders-disagree",
        "nothing-appended",
        "no-stop",
        "earlier-stop",
        "tail",
    ],
)
def test_an_unanchored_splice_keeps_the_template_render(model, closed, full, full_ids, reason):
    spliced, outcome = splice(model, "OP", closed, full, full_ids)
    assert spliced is None and reason in outcome


def _tool_call(call_id: str, table: str) -> list[dict]:
    return [{"id": call_id, "type": "function", "function": {"name": "query", "arguments": {"table": table}}}]


def test_the_hub_template_turn_continues_the_sampled_ids_it_would_rewrite():
    tokenizer = try_cached_tokenizer(GEMMA4_26B_A4B)
    if tokenizer is None:
        pytest.skip(f"{GEMMA4_26B_A4B} tokenizer unavailable")
    template = stock_template(GEMMA4_26B_A4B)
    kwargs = {"enable_thinking": True, "preserve_thinking": True}
    stop_ids = frozenset({tokenizer.eos_token_id, *tokenizer.convert_tokens_to_ids(["<turn|>", "<|tool_response>"])})
    stop_texts = tuple(tokenizer.convert_ids_to_tokens(sorted(stop_ids)))

    def ids(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def render(messages, add_generation_prompt) -> str:
        return tokenizer.apply_chat_template(
            messages, chat_template=template, add_generation_prompt=add_generation_prompt, tokenize=False, **kwargs
        )

    user = {"role": "user", "content": "List the tables."}
    opening = ids(render([user], True))
    # Sampled as the model wrote it: two blank lines before the close, which the template renders as one.
    written = (
        '<|channel>thought\nList them first.\n\n\n<channel|><|tool_call>call:query{table:<|"|>list<|"|>}<tool_call|>'
    )
    sampled = [*ids(written), tokenizer.convert_tokens_to_ids("<|tool_response>")]
    reply = {
        "role": "assistant",
        "content": "",
        "tool_calls": _tool_call("c1", "list"),
        "reasoning_content": "List them first.",
    }
    tool = {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"tables": ["train"]})}
    closed_text = render([user, reply], False)
    full_text = render([user, reply, tool], True)
    full_ids = ids(full_text)
    model = [*opening, *sampled]
    assert full_ids[: len(model)] != model, "the template no longer rewrites this turn: the case tests nothing"

    spliced, outcome = carry.splice_prompt(model, opening, closed_text, full_text, full_ids, stop_ids, stop_texts, ids)

    assert outcome == "spliced"
    assert spliced[: len(model) - 1] == model[:-1], "the next prompt does not continue the sampled ids"
    closed_ids = ids(closed_text)
    assert closed_ids[-1] in stop_ids
    assert spliced[len(model) - 1 :] == full_ids[len(closed_ids) - 1 :], "the appended tail is not the template's"
    assert tokenizer.decode(spliced[len(model) :]).endswith("<|channel>thought\n")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
