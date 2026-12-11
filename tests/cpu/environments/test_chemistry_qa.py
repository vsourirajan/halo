"""``chemistry_qa`` grades by the Litmus answer contract, runs its ``python`` tool on the sandbox it names, and refuses at
construction a sandbox whose interpreter cannot import RDKit."""

import json

import pytest

from halo.environments.organizations.environment import OrganizationEnvironment
from halo.environments.registry import build_environment
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.remote import RemoteSandbox
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tasks.chemistry import ChemistryQAEnvironment

_VERSION = SandboxResult(stdout="2025.09.5\n", returncode=0)
_FINAL_ANSWER = r"Final answer:\s*\*{0,2}\(?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
_CORRECT_ANSWER = r"Correct answer is\s*\*{0,2}([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
_COUNT_ROW = {
    "answer": "1.0",
    "answer_type": "float",
    "answer_format": "",
    "output_regex": _FINAL_ANSWER,
    "match": '{"rule": "exact"}',
    "use_box_format": False,
    "property_type": "",
}
_ADMET_ROW = {
    "answer": "1.96",
    "answer_type": "float",
    "answer_format": "",
    "output_regex": _CORRECT_ANSWER,
    "match": '{"abs_tol": 0.3, "rule": "abs_window"}',
    "use_box_format": False,
    "property_type": "",
}


class _ScriptedSandbox(SandboxExecutor):
    """Answers each run with the next scripted result and records what it ran."""

    isolated = True

    def __init__(self, *results: SandboxResult):
        self.results = list(results)
        self.runs: list[tuple[str, float, str]] = []

    def open_session(self):  # pragma: no cover
        raise NotImplementedError

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        self.runs.append((code, timeout, language))
        return self.results.pop(0)


def _reward(row: dict, response: str) -> float:
    env = ChemistryQAEnvironment(sandbox=_ScriptedSandbox(_VERSION), max_turns=3)
    episode_ids, _ = env.reset(["How many thiophene rings does Cc1ccc(NS(=O)(=O)c2cccs2)nc1 have?"], [row])
    env.step(episode_ids, [response])
    trajectory = env.get_trajectories(episode_ids)[0]
    env.cleanup(episode_ids)
    assert trajectory.done
    return trajectory.total_reward


@pytest.mark.parametrize(
    ("row", "response", "reward"),
    [
        ({"answer": "12.0", "property_type": "fragment", "use_box_format": False}, "So ((12))", 1.0),
        ({"answer": "12.0", "property_type": "fragment", "use_box_format": False}, "So ((11))", 0.0),
        ({"answer": "2.0", "property_type": "count", "use_box_format": True}, "\\boxed{2}", 1.0),
        # Litmus v0.2 rows: the row's own regex and a match rule carried as a JSON string.
        (_COUNT_ROW, "Final answer: 1", 1.0),
        (_COUNT_ROW, "Final answer: 2", 0.0),
        (_ADMET_ROW, "Correct answer is 2.1", 1.0),
        (_ADMET_ROW, "Correct answer is 2.5", 0.0),
    ],
)
def test_the_final_answer_is_graded_by_the_litmus_contract(row, response, reward):
    assert _reward(row, response) == reward


def test_the_python_tool_runs_each_call_on_the_sandbox():
    sandbox = _ScriptedSandbox(_VERSION, SandboxResult(stdout="1\n", returncode=0))
    env = ChemistryQAEnvironment(sandbox=sandbox, max_turns=4, tool_timeout=20.0)
    assert env.registry.names() == ["python"]
    description = env.get_tools_schema()[0]["function"]["description"]
    assert "RDKit 2025.09.5" in description and "20 s" in description

    episode_ids, _ = env.reset(["How many thiophene rings?"], [_COUNT_ROW])
    call = {"id": "call_1", "function": {"name": "python", "arguments": json.dumps({"code": "print(1)"})}}
    steps = env.step(episode_ids, ["Computing."], [{"tool_calls": [call]}])
    assert not steps[0].done
    assert sandbox.runs[-1] == ("print(1)", 20.0, "python")
    assert env.get_trajectories(episode_ids)[0].messages[-1].content.strip() == "1"

    env.step(episode_ids, ["Final answer: 1"])
    # Calls are unpriced: the grade is the whole return.
    assert env.get_trajectories(episode_ids)[0].total_reward == 1.0
    env.cleanup(episode_ids)


def test_a_sandbox_without_rdkit_stops_construction():
    missing = SandboxResult(stderr="ModuleNotFoundError: No module named 'rdkit'", returncode=1)
    with pytest.raises(RuntimeError, match="cannot import rdkit"):
        ChemistryQAEnvironment(sandbox=_ScriptedSandbox(missing))
    unreachable = SandboxResult(error="remote sandbox error: connection refused")
    with pytest.raises(RuntimeError, match="connection refused"):
        ChemistryQAEnvironment(sandbox=_ScriptedSandbox(unreachable))


def test_without_the_probe_nothing_runs_at_construction():
    sandbox = _ScriptedSandbox()
    env = ChemistryQAEnvironment(sandbox=sandbox, rdkit_probe=False)
    assert sandbox.runs == []
    assert "with RDKit installed" in env.get_tools_schema()[0]["function"]["description"]


def test_the_remote_backend_is_named_from_the_config():
    env = build_environment(
        "chemistry_qa", {"sandbox_backend": "remote", "sandbox_url": "http://sandbox:8080", "rdkit_probe": False}
    )
    assert isinstance(env.sandbox, RemoteSandbox)
    assert env.sandbox.endpoint == "http://sandbox:8080/run_code"


def test_an_organization_takes_chemistry_qa_as_its_task():
    """Unpriced calls keep the task's tool pay under its grade, which an organization requires."""
    remote = {"sandbox_backend": "remote", "sandbox_url": "http://sandbox:8080", "rdkit_probe": False}
    env = build_environment(
        "organization",
        {"task_environment": "chemistry_qa", "task_environment_kwargs": remote, "task_shares_state": False},
    )
    assert isinstance(env, OrganizationEnvironment)
    assert "python" in {schema["function"]["name"] for schema in env.get_tools_schema()}
    assert env.requires_answer


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
