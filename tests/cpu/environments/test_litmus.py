#!/usr/bin/env python
"""Litmus scoring matches NeMo-Gym's litmus_agent verifier on its own example rollouts, and on the extraction and rule
edges it documents; the environment carries a row's contract from the rollout context and refuses a broken one."""

import json

import pytest

from halo.environments.registry import build_environment
from halo.environments.tasks.litmus_grader import litmus_reward, resolve_contract

# (response tail, expected_answer, row contract, reward NeMo-Gym's verifier gave) from its example_rollouts.jsonl.
_GYM_ROLLOUTS = [
    ("((1))", "1", {"property_type": "fragment", "use_box_format": False}, 1.0),
    ("Answer: Carboxyl group (carboxylic acid).", "carboxylic acid", {"answer_type": "string", "answer_format": "fmt_18"}, 0.0),
    (
        "approximately\n\n\\[\n\\boxed{18.02\\ \\text{g/mol}}\n\\]",
        "18.02",
        {"answer_type": "float", "answer_format": "fmt_07", "match": {"rule": "abs_window", "abs_tol": 0.1}},
        1.0,
    ),
    (
        "gives \\(2 + 1 = 3\\) heavy atoms.\n\nTherefore:\n\n((3))",
        "3",
        {"answer_type": "float", "answer_format": "fmt_00", "match": {"rule": "exact"}},
        1.0,
    ),
    ("<final_answer>yes</final_answer>", "true", {"answer_type": "bool", "answer_format": "fmt_15"}, 1.0),
]


@pytest.mark.parametrize(("response", "expected", "row", "reward"), _GYM_ROLLOUTS)
def test_rewards_match_the_gym_verifier_on_its_example_rollouts(response, expected, row, reward):
    assert litmus_reward(response, expected, row) == reward


def test_the_last_match_is_scored_and_a_row_regex_wins_over_its_format():
    row = {"answer_type": "float", "answer_format": "fmt_00", "match": {"rule": "exact"}}
    assert litmus_reward("((3)) wait, actually ((5))", "5", row) == 1.0
    assert litmus_reward("((3)) wait, actually ((5))", "3", row) == 0.0
    regex = {**row, "output_regex": r"VALUE=(\S+)"}
    assert litmus_reward("((9)) VALUE=4", "4", regex) == 1.0


def test_tolerances_and_windows():
    float_row = {"answer_type": "float", "answer_format": "fmt_07"}
    assert litmus_reward("\\boxed{2.0000001}", "2", float_row) == 1.0
    assert litmus_reward("\\boxed{2.01}", "2", float_row) == 0.0
    relative = {**float_row, "match": {"rule": "rel_window", "rel_tol": 0.01}}
    assert litmus_reward("\\boxed{100.9}", "100", relative) == 1.0
    assert litmus_reward("\\boxed{101.1}", "100", relative) == 0.0


def test_a_legacy_bool_row_parses_as_a_number_and_matches_rounded():
    """Legacy discrete rows keep numeric exact matching, so a captured 2 is not coerced to true."""
    row = {"property_type": "presence", "use_box_format": True}
    assert resolve_contract(row) == ("bool", "float", {"rule": "exact"})
    assert litmus_reward("\\boxed{1}", "1", row) == 1.0
    assert litmus_reward("\\boxed{2}", "1", row) == 0.0


def test_no_value_or_nan_scores_zero():
    row = {"answer_type": "float", "answer_format": "fmt_00"}
    assert litmus_reward("no parentheses here", "3", row) == 0.0
    assert litmus_reward("((nan))", "3", row) == 0.0


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"answer_type": "integer"}, "answer_type='integer'"),
        ({"property_type": "smell"}, "property_type='smell'"),
        ({"answer_type": "float", "answer_format": "fmt_99"}, "fmt_99"),
        ({"answer_type": "float", "match": {"abs_tol": 1}}, "must name a 'rule'"),
        ({"answer_type": "float", "match": {"rule": "fuzzy"}}, "'fuzzy'"),
        ({"answer_type": "float", "output_regex": r"(a)(b)"}, "exactly one capture group"),
    ],
)
def test_a_broken_contract_fails_loudly(row, match):
    with pytest.raises(ValueError, match=match):
        litmus_reward("((1)) ab", "1", row)


def test_the_environment_grades_from_the_rollout_context():
    env = build_environment("litmus", {})
    context = {
        "answer": "18.02",
        "answer_type": "float",
        "answer_format": "fmt_07",
        "match": json.dumps({"rule": "abs_window", "abs_tol": 0.1}),
        "use_box_format": False,
    }
    traj = env._reset_single([{"role": "user", "content": "MW of water? Give \\boxed{...}."}], context)
    assert traj.info["litmus_contract"]["match"] == {"rule": "abs_window", "abs_tol": 0.1}
    traj.info.update(completed=True, final_response="It is \\boxed{18.05}")
    assert env._grade_episode(traj).objective == 1.0
    traj.info["final_response"] = "It is \\boxed{18.5}"
    assert env._grade_episode(traj).objective == 0.0
    with pytest.raises(ValueError, match="maps to none"):
        env._reset_single([{"role": "user", "content": "q"}], {"answer": "1"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
