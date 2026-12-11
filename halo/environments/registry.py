"""Registry mapping ``env_type`` strings to environment factories. Built-ins register at import
time; custom types via register_environment(). build_environment() instantiates by name or from a resolved
:class:`RegisteredEnvironment`."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ray import cloudpickle

from halo.environments.environment_base import EnvironmentBase
from halo.environments.mixture import MixtureEnvironment
from halo.environments.organizations.environment import OrganizationEnvironment
from halo.environments.protocols.mcp import build_mcp_environment
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.protocols.react import build_react_math_environment, build_react_search_environment
from halo.environments.tasks.chemistry import ChemistryQAEnvironment
from halo.environments.tasks.coding.code_contests import CodeContestsEnvironment
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tasks.drug_discovery import DrugDiscoveryEnvironment
from halo.environments.tasks.litmus import LitmusEnvironment
from halo.environments.tasks.qa import ExamQAEnvironment, build_qa_search_environment
from halo.environments.tools.definitions import NativeToolRegistry
from halo.environments.tools.toolsets import (
    build_code_tools,
    build_combined_tools,
    build_math_tools,
    build_python_tools,
)

logger = logging.getLogger(__name__)

_environment_registry: dict[str, Callable[[dict[str, Any]], EnvironmentBase]] = {}


def _unpickle_registered_environment(name: str, factory_bytes: bytes) -> "RegisteredEnvironment":
    try:
        factory = cloudpickle.loads(factory_bytes)
    except ModuleNotFoundError as e:
        if e.name is None:
            raise
        raise ModuleNotFoundError(
            f"Environment type '{name}': its factory needs module '{e.name}', which this process cannot import. A "
            f"Ray actor unpickles the factory registered in the training process, so '{e.name}' must be importable on "
            f"every node: install it there or put its directory on PYTHONPATH.",
            name=e.name,
        ) from e
    return RegisteredEnvironment(name, factory)


@dataclass(frozen=True)
class RegisteredEnvironment:
    """A registry name with the factory it resolved to where it was registered. A Ray actor is a fresh process whose
    registry holds only the built-ins, so it builds from the factory it is handed, not from the name."""

    name: str
    factory: Callable[[dict[str, Any]], EnvironmentBase]

    def __reduce__(self):
        # cloudpickle stores whatever the factory reaches in a module as an import of that module; unpickled in our own
        # call, a module the receiving process lacks is reported by name.
        return _unpickle_registered_environment, (self.name, cloudpickle.dumps(self.factory))


EnvironmentSpec = str | RegisteredEnvironment | tuple[type, dict[str, Any]]


def register_environment(
    name: str,
    factory: Callable[[dict[str, Any]], EnvironmentBase],
    override: bool = False,
) -> None:
    name = name.lower()
    if name in _environment_registry and not override:
        raise ValueError(f"Environment type '{name}' is already registered. Use override=True to replace it.")
    _environment_registry[name] = factory
    logger.debug(f"Registered environment type: {name}")


def resolve_environment(env_type: str) -> RegisteredEnvironment:
    """The lowercased ``env_type`` paired with the factory registered under it in this process; raises ``ValueError``
    on an unknown name."""
    name = env_type.lower()
    if name not in _environment_registry:
        available = sorted(_environment_registry.keys())
        raise ValueError(
            f"Unknown environment type: '{name}'. "
            f"Available types: {available}. "
            f"Use register_environment() to add custom types, "
            f"or pass environment_cls directly to the trainer."
        )
    return RegisteredEnvironment(name, _environment_registry[name])


def build_environment(env_type: EnvironmentSpec, env_config: dict[str, Any]) -> EnvironmentBase:
    """``kwargs`` of an explicit ``(cls, kwargs)`` pair override ``env_config``."""
    if isinstance(env_type, tuple):
        cls, kwargs = env_type
        return cls(**{**env_config, **kwargs})
    if isinstance(env_type, RegisteredEnvironment):
        return env_type.factory(env_config)
    if not isinstance(env_type, str):
        raise TypeError(f"env_type must be str, RegisteredEnvironment or (cls, kwargs) tuple, got {type(env_type)}")
    return resolve_environment(env_type).factory(env_config)


def get_registered_environments() -> list[str]:
    return sorted(_environment_registry.keys())


def _build_native_combined(search_backend: str | None = None, **kwargs) -> NativeToolUseEnvironment:
    return NativeToolUseEnvironment(tool_registry=build_combined_tools(search_backend=search_backend), **kwargs)


def _build_organization(
    task_environment: str, task_environment_kwargs: dict[str, Any] | None = None, **kwargs
) -> OrganizationEnvironment:
    """``task_environment`` names the registered type serving the task, built from ``task_environment_kwargs``; in a
    Ray actor only the built-in types resolve by name. Each agent's task-tool turn is a turn of the one task episode,
    so the task's ``max_turns`` defaults to the organization's."""
    task_kwargs = {"max_turns": kwargs.get("max_turns") or OrganizationEnvironment.DEFAULT_MAX_TURNS}
    task_kwargs.update(task_environment_kwargs or {})
    return OrganizationEnvironment(build_environment(task_environment, task_kwargs), **kwargs)


def _build_mixture(
    environments: dict[str, dict[str, Any]], route_field: str = "environment", **kwargs
) -> MixtureEnvironment:
    """``environments`` maps each route to ``{environment_type, environment_kwargs}``; the mixture's own kwargs are
    every routed environment's defaults, its ``environment_kwargs`` overriding them."""
    built = {}
    for name, spec in environments.items():
        unknown = set(spec) - {"environment_type", "environment_kwargs"}
        if unknown or "environment_type" not in spec:
            raise ValueError(
                f"mixture environment {name!r} takes environment_type and environment_kwargs, got {sorted(spec)}"
            )
        built[name] = build_environment(spec["environment_type"], {**kwargs, **(spec.get("environment_kwargs") or {})})
    return MixtureEnvironment(built, route_field=route_field, **kwargs)


def _register_builtins():
    """Every factory forwards the full env_config, so YAML ``environment_kwargs`` reach the environment."""
    register_environment("react_math", lambda c: build_react_math_environment(**c))
    register_environment("react_search", lambda c: build_react_search_environment(**c))

    register_environment(
        "native_math",
        lambda c: NativeToolUseEnvironment(
            tool_registry=NativeToolRegistry.combine(build_math_tools(), build_python_tools()), **c
        ),
    )
    register_environment(
        "native_coding",
        lambda c: NativeToolUseEnvironment(
            tool_registry=build_code_tools(language="python", tool_name="python_repl"), **c
        ),
    )
    register_environment("native_combined", lambda c: _build_native_combined(**c))

    register_environment("mcp", lambda c: build_mcp_environment(**c))
    register_environment("swe", lambda c: SweEnvironment(**c))

    register_environment("qa_search", lambda c: build_qa_search_environment(**c))
    # One environment; only the default output_comparison differs.
    register_environment("code_contests", lambda c: CodeContestsEnvironment(**c))
    register_environment("codeforces", lambda c: CodeContestsEnvironment(**{"output_comparison": "tokens", **c}))
    register_environment("exam_qa", lambda c: ExamQAEnvironment(**c))
    register_environment("litmus", lambda c: LitmusEnvironment(**c))
    register_environment("drug_discovery", lambda c: DrugDiscoveryEnvironment(**c))
    register_environment("chemistry_qa", lambda c: ChemistryQAEnvironment(**c))
    register_environment("organization", lambda c: _build_organization(**c))
    register_environment("mixture", lambda c: _build_mixture(**c))


_register_builtins()
