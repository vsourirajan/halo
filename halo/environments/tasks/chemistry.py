"""RDKit chemistry QA: a Litmus-contract row answered with a ``python`` tool whose sandboxed interpreter has RDKit,
graded by :class:`~halo.environments.tasks.litmus.LitmusEnvironment`'s answer contract."""

import functools

from halo.config_validation import require_bool, require_finite
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.repl import run_code_via_sandbox
from halo.environments.tasks.litmus import LitmusEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter


class ChemistryQAEnvironment(LitmusEnvironment):
    """One ``python`` tool runs a complete script per call on the sandbox, so calls share no state and an organization
    may run its agents' calls in parallel (``task_shares_state: false``). Construction runs ``import rdkit`` there and
    raises where it fails, unless ``rdkit_probe`` is off, so a sandbox without RDKit stops a launch instead of failing
    every call of every episode."""

    DEFAULT_MAX_TURNS = 12
    # A call returns what the script printed, which says nothing about the answer: unpriced, the grade is the whole
    # objective, and an organization takes the task as configured.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SYSTEM_PROMPT = (
        "You answer questions about molecules given as SMILES. The python tool runs a complete Python script with "
        "RDKit installed and returns what it prints: compute the property with RDKit rather than estimating it. "
        "State your final answer in the format the question asks for."
    )

    def __init__(
        self,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict | None = None,
        tool_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        rdkit_probe: bool = True,
        system_prompt: str | None = None,
        **kwargs,
    ):
        owner = type(self).__name__
        require_bool(owner, rdkit_probe=rdkit_probe)
        require_finite(owner, gt=0, tool_timeout=tool_timeout)
        self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url, **(sandbox_options or {}))
        warn_if_unisolated(self.sandbox, owner)
        self.rdkit_version = self._probe_rdkit(tool_timeout) if rdkit_probe else None
        super().__init__(
            tool_registry=self._python_tool(tool_timeout),
            system_prompt=system_prompt or self.SYSTEM_PROMPT,
            **kwargs,
        )

    def _probe_rdkit(self, timeout: float) -> str:
        result = self.sandbox.run("import rdkit\nprint(rdkit.__version__)", timeout=timeout)
        version = result.stdout.strip()
        if result.error or result.timed_out or result.returncode != 0 or not version:
            detail = result.error or ("timed out" if result.timed_out else result.stderr.strip()[-300:] or "no output")
            raise RuntimeError(
                f"{type(self).__name__}'s sandbox ({type(self.sandbox).__name__}) cannot import rdkit ({detail}), so "
                "the python tool would fail every call. Serve it from an interpreter with RDKit, or set "
                "rdkit_probe: false."
            )
        return version

    def _python_tool(self, timeout: float) -> NativeToolRegistry:
        runtime = f"RDKit {self.rdkit_version}" if self.rdkit_version else "RDKit"
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="python",
                description=(
                    f"Execute a complete Python script with {runtime} installed and return what it prints. Each call "
                    f"is a fresh interpreter with no stdin and a {timeout:g} s limit: print the values you need, and "
                    "redefine anything an earlier call made."
                ),
                parameters=[ToolParameter(name="code", type="string", description="The complete Python script.")],
                handler=functools.partial(
                    run_code_via_sandbox, runner=self.sandbox, timeout=timeout, language="python"
                ),
            )
        )
        return registry
