#!/usr/bin/env python
"""In-process DrugDiscoveryEnvironment (zero sandbox): 5 workbench tools, assay budget enforcement, AST-guarded
2D pharmacophore predicate grading, 3D interaction point matching, closed-book Litmus passthrough, and RLCR
OrganizationEnvironment integration."""

import asyncio
import json

import pytest

from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.organizations import toolbox
from halo.environments.organizations.environment import BUDGET_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import play_episode
from halo.environments.tasks.drug_discovery_grader import (
    drug_discovery_reward,
    evaluate_predicate_on_molecules,
    grade_interaction_points_3d,
    grade_predicate_f1,
)
from tests.common.scripted_engine import ScriptedEngine, Turn, call, has_acted, read_so_far

_DMTA_WORKBENCH = {
    "assay_budget": 2,
    "molecules": {
        "CMPD_A": {"smiles": "Cc1ccccc1C(=O)O", "mw": 136.15, "hbd": 1, "hba": 2},
        "CMPD_B": {"smiles": "COc1ccc(NC(=O)C)cc1", "mw": 165.19, "hbd": 1, "hba": 2},
    },
    "assays": {
        "CMPD_A": {"pIC50": 6.1, "hERG_risk": 0.72, "logD": 2.4},
        "CMPD_B": {"pIC50": 7.8, "hERG_risk": 0.14, "logD": 1.6},
    },
    "kb": {
        "patents": [
            {"claim_id": "US-101", "scaffold": "benzoic acid", "blocked": True},
            {"claim_id": "US-202", "scaffold": "acetanilide", "blocked": False},
        ],
        "pocket_residues": [
            {"res": "ASP113", "x": 10.0, "y": 2.0, "z": -3.0, "role": "anion"},
            {"res": "PHE290", "x": 14.5, "y": 5.0, "z": 0.5, "role": "aromatic"},
        ],
    },
}

_PREDICATE_TRAIN = [
    {"id": "A1", "active": True, "features": {"hbd": 2, "aromatic_rings": 2, "mw": 310.0}},
    {"id": "A2", "active": True, "features": {"hbd": 3, "aromatic_rings": 2, "mw": 340.0}},
    {"id": "I1", "active": False, "features": {"hbd": 0, "aromatic_rings": 2, "mw": 290.0}},
    {"id": "I2", "active": False, "features": {"hbd": 2, "aromatic_rings": 0, "mw": 250.0}},
]

_PREDICATE_TEST = [
    {"id": "TA1", "active": True, "features": {"hbd": 2, "aromatic_rings": 3, "mw": 360.0}},
    {"id": "TI1", "active": False, "features": {"hbd": 1, "aromatic_rings": 1, "mw": 280.0}},
]


def _tool_call(name: str, call_id: str, **arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_workbench_tools_and_assay_budget_enforcement():
    env = build_environment("drug_discovery", {})
    context = {
        "answer": "CMPD_B",
        "answer_type": "string",
        "answer_format": "fmt_07",
        "workbench": json.dumps(_DMTA_WORKBENCH),
    }
    ids, _ = env.reset(["Pick the non-patented high-potency lead."], [context])

    # Inspect + KB search + calculate
    out = env.step(
        ids,
        [""],
        [
            {
                "tool_calls": [
                    _tool_call("inspect_molecule", "c1", mol_id="list"),
                    _tool_call("inspect_molecule", "c2", mol_id="CMPD_B"),
                    _tool_call("query_knowledge_base", "c3", table="patents", query="acetanilide"),
                    _tool_call("calculate", "c4", expression="7.8 - 6.1"),
                ]
            }
        ],
    )[0]
    assert not out.done
    tool_msgs = [m.content for m in out.trajectory.messages if m.role == "tool"]
    assert "CMPD_A" in tool_msgs[0] and "CMPD_B" in tool_msgs[0]
    assert "COc1ccc(NC(=O)C)cc1" in tool_msgs[1]
    assert "US-202" in tool_msgs[2] and "US-101" not in tool_msgs[2]
    assert tool_msgs[3].startswith("1.7")

    # Spend 2 assay queries (budget=2), re-query a cached pair (free), then hit ToolBudgetExhausted on 3rd distinct
    out = env.step(
        ids,
        [""],
        [
            {
                "tool_calls": [
                    _tool_call("query_assay", "a1", mol_id="CMPD_A", assay_name="pIC50"),
                    _tool_call("query_assay", "a2", mol_id="CMPD_B", assay_name="pIC50"),
                    _tool_call("query_assay", "a3", mol_id="CMPD_B", assay_name="pIC50"),  # cached
                    _tool_call("query_assay", "a4", mol_id="CMPD_B", assay_name="hERG_risk"),  # over budget
                ]
            }
        ],
    )[0]
    assay_msgs = [m.content for m in out.trajectory.messages if m.role == "tool"][-4:]
    assert json.loads(assay_msgs[0])["assay_calls_remaining"] == 1
    assert json.loads(assay_msgs[1])["assay_calls_remaining"] == 0
    assert json.loads(assay_msgs[2])["value"] == 7.8
    assert "budget exhausted" in assay_msgs[3].lower()

    # Final answer grades via litmus contract
    done = env.step(ids, ["Selected lead: \\boxed{CMPD_B}"], [{}])[0]
    assert done.done
    metrics = env.rollout_metrics(done.trajectory)
    assert metrics["reward/objective"] == 1.0
    assert metrics["drug_discovery/assay_queries_used"] == 2.0
    assert metrics["drug_discovery/assay_budget_frac"] == 1.0


def test_closed_book_litmus_passthrough_refuses_workbench_tools():
    env = build_environment("drug_discovery", {})
    context = {
        "answer": "18.02",
        "answer_type": "float",
        "answer_format": "fmt_07",
        "match": json.dumps({"rule": "abs_window", "abs_tol": 0.1}),
    }
    ids, _ = env.reset(["MW of water? Give \\boxed{...}."], [context])
    step = env.step(ids, [""], [{"tool_calls": [_tool_call("query_assay", "q1", mol_id="X", assay_name="logD")]}])[0]
    assert "closed-book" in step.trajectory.messages[-1].content.lower()

    done = env.step(ids, ["\\boxed{18.02}"], [{}])[0]
    assert env.rollout_metrics(done.trajectory)["reward/objective"] == 1.0


def test_predicate_f1_gives_full_credit_above_chance_and_little_to_near_constant_rules():
    molecules = [{"id": f"A{i}", "active": True, "features": {"x": i}} for i in range(10)]
    molecules += [{"id": f"I{i}", "active": False, "features": {"x": 10 + i}} for i in range(10)]
    # 9 of 10 actives and 2 of 10 inactives predicted active: F1 0.857, balanced accuracy 0.85.
    decent = "def is_active(mol):\n    return 1 <= mol['x'] <= 11\n"
    assert grade_predicate_f1(decent, molecules) == pytest.approx(0.8571, abs=1e-3)
    near_constant = "def is_active(mol):\n    return mol['x'] < 19\n"
    assert grade_predicate_f1(near_constant, molecules) < 0.2


def test_smdd_type1_predicate_eval_and_ast_guard():
    good_code = "def is_active(mol):\n    return mol['hbd'] >= 2 and mol['aromatic_rings'] >= 2\n"
    train_metrics = evaluate_predicate_on_molecules(good_code, _PREDICATE_TRAIN)
    assert train_metrics["f1"] == 1.0
    assert grade_predicate_f1(f"```python\n{good_code}```", _PREDICATE_TEST) == 1.0

    # Escape attempt must be rejected by AST guard
    bad_code = "import os\ndef is_active(mol): return True\n"
    assert "error" in evaluate_predicate_on_molecules(bad_code, _PREDICATE_TRAIN)
    assert grade_predicate_f1(bad_code, _PREDICATE_TEST) == 0.0

    # Full episode via eval_predicate tool
    env = build_environment("drug_discovery", {})
    ctx = {
        "grading_mode": "predicate_f1",
        "answer": json.dumps(_PREDICATE_TEST),
        "workbench": json.dumps({"predicate_train": _PREDICATE_TRAIN}),
    }
    ids, _ = env.reset(["Find 2D pharmacophore predicate."], [ctx])
    step = env.step(ids, [""], [{"tool_calls": [_tool_call("eval_predicate", "p1", predicate_code=good_code)]}])[0]
    assert json.loads(step.trajectory.messages[-1].content)["f1"] == 1.0
    done = env.step(ids, [f"```python\n{good_code}```"], [{}])[0]
    assert env.rollout_metrics(done.trajectory)["reward/objective"] == 1.0


def test_smdd_type2_interaction_points_3d_matching():
    expected = [
        {"x": 10.0, "y": 2.0, "z": -3.0, "type": "Donor"},
        {"x": 14.5, "y": 5.0, "z": 0.5, "type": "Aromatic"},
        {"x": 8.0, "y": 6.0, "z": 1.0, "type": "Hydrophobic"},
    ]
    # Permuted order within 1.5 A -> 1.0
    csv_good = "14.2,5.1,0.4,Aromatic\n8.5,6.2,1.1,Hydrophobic\n10.3,2.0,-2.8,Donor"
    assert grade_interaction_points_3d(csv_good, expected, distance_tol=1.5) == 1.0

    # Wrong type on one point -> 2/3
    csv_partial = "14.2,5.1,0.4,Aromatic\n8.5,6.2,1.1,Cation\n10.3,2.0,-2.8,Donor"
    assert grade_interaction_points_3d(csv_partial, expected, distance_tol=1.5) == pytest.approx(2 / 3)

    # Dispatch through drug_discovery_reward
    score = drug_discovery_reward(
        csv_good,
        json.dumps(expected),
        {"grading_mode": "interaction_points_3d", "distance_tol": 1.5},
    )
    assert score == 1.0


def test_interaction_points_are_solved_only_when_every_site_matches():
    expected = [
        {"x": 10.0, "y": 2.0, "z": -3.0, "type": "Donor"},
        {"x": 14.5, "y": 5.0, "z": 0.5, "type": "Aromatic"},
        {"x": 8.0, "y": 6.0, "z": 1.0, "type": "Hydrophobic"},
    ]
    context = {"grading_mode": "interaction_points_3d", "distance_tol": 1.5, "answer": json.dumps(expected)}
    for response, objective, solved in (
        ("14.2,5.1,0.4,Aromatic\n8.5,6.2,1.1,Hydrophobic\n10.3,2.0,-2.8,Donor", 1.0, 1.0),
        ("14.2,5.1,0.4,Aromatic\n8.5,6.2,1.1,Cation\n10.3,2.0,-2.8,Donor", 2 / 3, 0.0),
    ):
        env = build_environment("drug_discovery", {})
        ids, _ = env.reset(["Map the pocket."], [context])
        metrics = env.rollout_metrics(env.step(ids, [response], [{}])[0].trajectory)
        assert metrics["reward/objective"] == pytest.approx(objective)
        assert metrics["outcome/solve_rate"] == solved


def test_knowledge_base_query_matches_any_comma_separated_term():
    env = build_environment("drug_discovery", {})
    context = {"answer": "US-202", "answer_type": "string", "workbench": json.dumps(_DMTA_WORKBENCH)}
    ids, _ = env.reset(["Check the patents."], [context])
    calls = [_tool_call("query_knowledge_base", "k1", table="patents", query="US-101, acetanilide")]
    step = env.step(ids, [""], [{"tool_calls": calls}])[0]
    result = json.loads(step.trajectory.messages[-1].content)
    assert result["total_matches"] == 2


@pytest.mark.parametrize(
    ("response", "answer_format", "expected", "score"),
    [
        ("((PAT_04, pyrazole, 7.98))", "fmt_00", "PAT_04", 1.0),
        (
            "<final_answer>\nCompound Identifier: SAR_02\npIC50_on_target: 8.1\nDelta: 2.9\n</final_answer>",
            "fmt_15",
            "SAR_02",
            1.0,
        ),
        ("so the lead is \\boxed{\\,\\text{CHEM_06}\\,}", "fmt_07", "CHEM_06", 1.0),
        ("the lead is \\boxed{\\text{CMPD\\_06}}", "fmt_07", "CMPD_06", 1.0),
        ("((CMPD\\_06, QED 0.91))", "fmt_00", "CMPD_06", 1.0),
        ("the lead is \\boxed{\\text{CMPD\\_07}}", "fmt_07", "CMPD_06", 0.0),
        ("[Answer: HIT_10]", "fmt_04", "HIT_08", 0.0),
        ("((CMPD_02 or CMPD_03, both QED 0.85))", "fmt_00", "CMPD_02", 0.0),
        ("CMPD_03 has the best QED, so ((the third compound))", "fmt_00", "CMPD_03", 0.0),
    ],
)
def test_candidate_id_answers_grade_the_named_id_not_the_whole_wrapper(response, answer_format, expected, score):
    contract = {"grading_mode": "litmus", "answer_type": "string", "answer_format": answer_format, "match": None}
    assert drug_discovery_reward(response, expected, contract) == score


def test_candidate_id_fallback_leaves_non_id_answers_to_the_contract():
    contract = {"grading_mode": "litmus", "answer_type": "string", "answer_format": "fmt_04", "match": None}
    assert drug_discovery_reward("[Answer: NLRP3 is the target]", "NLRP3", contract) == 0.0
    assert drug_discovery_reward("[Answer: NLRP3]", "NLRP3", contract) == 1.0


def test_candidate_id_fallback_honors_output_regex():
    contract = {
        "grading_mode": "litmus",
        "answer_type": "string",
        "output_regex": r"<id>(.*?)</id>",
        "match": None,
    }
    assert drug_discovery_reward("<id>CMPD_06 (LE=0.41)</id>", "CMPD_06", contract) == 1.0
    assert drug_discovery_reward("((CMPD_06))", "CMPD_06", contract) == 0.0


def test_organization_swarm_plays_drug_discovery_workbench_end_to_end():
    """CEO hires two specialists who split assay & patent checks across the shared in-process workbench."""
    context = {
        "answer": "CMPD_B",
        "answer_type": "string",
        "answer_format": "fmt_07",
        "workbench": json.dumps(_DMTA_WORKBENCH),
        BUDGET_KEY: 2,
    }

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            hire_a = call(
                toolbox.HIRE,
                name="screen",
                role="Assay Screener",
                description="Query pIC50 for CMPD_A and CMPD_B.",
                tools=["query_assay"],
            )
            hire_b = call(
                toolbox.HIRE,
                name="ip",
                role="Patent Analyst",
                description="Check patent freedom to operate.",
                tools=["query_knowledge_base"],
            )
            return Turn(calls=(hire_a, hire_b, call(toolbox.EXIT_PLAN_MODE)))
        if "The task has ended" in seen:
            return Turn(
                calls=(
                    call(toolbox.FIRE, name="screen", delivered="pIC50", shortfalls="none", category="met", score=9),
                    call(toolbox.FIRE, name="ip", delivered="FTO", shortfalls="none", category="met", score=9),
                )
            )
        if "Report from screen" in seen and "Report from ip" in seen:
            return Turn(text="Lead compound: \\boxed{CMPD_B}")
        return Turn(calls=(call(toolbox.WAIT),))

    def screener(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(
                    call("query_assay", mol_id="CMPD_A", assay_name="pIC50"),
                    call("query_assay", mol_id="CMPD_B", assay_name="pIC50"),
                )
            )
        if "7.8" in seen and "ReportToCEO" not in seen:
            return Turn(calls=(call(toolbox.REPORT, status="done", summary="CMPD_B pIC50=7.8 > CMPD_A 6.1"),))
        return Turn(text="done")

    def patent_analyst(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(calls=(call("query_knowledge_base", table="patents", query="acetanilide"),))
        if "US-202" in seen and "ReportToCEO" not in seen:
            return Turn(calls=(call(toolbox.REPORT, status="done", summary="CMPD_B unblocked"),))
        return Turn(text="done")

    async def run():
        env = build_environment("organization", {"task_environment": "drug_discovery"})
        played = await play_episode(
            env,
            "Select the unblocked high-potency lead (\\boxed{...}).",
            context,
            bind_episode_effort(context, env, max_tokens=512),
            ScriptedEngine(ceo=ceo, screen=screener, ip=patent_analyst),
            RolloutConfig(max_tokens=512, capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda exc: False,
        )
        return env, played.trajectory

    env, trajectory = asyncio.run(run())
    metrics = env.rollout_metrics(trajectory)
    assert metrics["org/hires"] == 2.0
    assert metrics["reward/objective"] == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
