"""The organization's tool schemas (Table 1 of RLCR: planning, roster, channels, targeted messages, archive, a private
todo list) and which of them an agent holds in each phase. Their behavior lives on the episode that runs them."""

import copy
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from halo.environments.organizations.board import FULL, LIGHT, MUTED
from halo.environments.organizations.mandates import REVIEW_CATEGORIES
from halo.environments.tools.definitions import NativeTool, ToolParameter

ENTER_PLAN_MODE = "EnterOrgPlanMode"
WRITE_PLAN = "WritePlan"
EXIT_PLAN_MODE = "ExitOrgPlanMode"
HIRE = "HireOrgAgent"
FIRE = "FireOrgAgent"
UPDATE_TOOLS = "UpdateOrgAgentTools"
CREATE_CHANNELS = "CreateChannels"
POST = "PostToChannel"
LIST_CHANNELS = "ListChannels"
VIEW_CHANNEL = "ViewChannelMessages"
SEARCH = "SearchChannelMessages"
SUBSCRIBE = "SetChannelSubscription"
REACT = "ReactToMessage"
SEND = "SendMessage"
WAIT = "WaitForMessages"
REPORT = "ReportToCEO"
LIST_ARCHIVE = "ListArchive"
VIEW_ARCHIVE = "ViewArchiveFile"
WRITE_ARCHIVE = "WriteToArchive"
EDIT_ARCHIVE = "EditArchiveFile"
MOVE_ARCHIVE = "MoveArchiveFile"
TODO = "TodoWrite"

REPORT_STATUSES = ("in_progress", "done", "blocked")
TODO_STATUSES = ("pending", "in_progress", "done")
_LEVELS = [FULL, LIGHT, MUTED]
_STRING_LIST = {"type": "array", "items": {"type": "string"}}
_TODO_LIST = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"content": {"type": "string"}, "status": {"type": "string", "enum": list(TODO_STATUSES)}},
        "required": ["content", "status"],
    },
}


def _param(name: str, kind: str, description: str, *, required: bool = True, enum=None) -> ToolParameter:
    return ToolParameter(name=name, type=kind, description=description, enum=enum, required=required)


def _tool(
    name: str, description: str, *parameters: ToolParameter, arrays: dict[str, dict] | None = None
) -> NativeTool:
    """``arrays`` carries the full schema of each array parameter, which :class:`ToolParameter` has no field for."""
    tool = NativeTool(name=name, description=description, parameters=list(parameters))
    if not arrays:
        return tool
    schema = tool.to_openai_schema()["function"]["parameters"]
    for parameter, items in arrays.items():
        schema["properties"][parameter] = {**items, "description": schema["properties"][parameter]["description"]}
    return replace(tool, input_schema=schema)


_ATTACHMENTS = _param("attachments", "array", "Archive paths to attach.", required=False)

ORGANIZATION_TOOLS: dict[str, NativeTool] = {
    tool.name: tool
    for tool in (
        _tool(
            ENTER_PLAN_MODE,
            "Enter plan mode to redesign the organization: plan, queue hires and create channels; the task's own tools "
            "wait until you exit.",
        ),
        _tool(
            WRITE_PLAN,
            "Write the organization's plan to plan.md in the archive.",
            _param("content", "string", "The plan, in markdown."),
        ),
        _tool(EXIT_PLAN_MODE, "Leave plan mode: queued hires start work at your current time."),
        _tool(
            HIRE,
            "Hire a specialist. It starts from its role description and the task.",
            _param("name", "string", "Its handle: lowercase letters, digits, '-' and '_'."),
            _param("role", "string", "Its role title."),
            _param("description", "string", "What it is responsible for and how it should work."),
            _param("tools", "array", "The task tools it may use; all of them when omitted.", required=False),
            arrays={"tools": _STRING_LIST},
        ),
        _tool(
            FIRE,
            "Release a specialist, freeing its slot. Once the task has ended, every release needs an exit review.",
            _param("name", "string", "The specialist's handle."),
            _param("delivered", "string", "What it delivered.", required=False),
            _param(
                "shortfalls", "string", "What it fell short on; none, where it fell short on nothing.", required=False
            ),
            _param("category", "string", "How its work measured up.", required=False, enum=list(REVIEW_CATEGORIES)),
            _param("score", "integer", "A score from 0 to 10.", required=False),
        ),
        _tool(
            UPDATE_TOOLS,
            "Set which task tools a specialist may use.",
            _param("name", "string", "The specialist's handle."),
            _param("tools", "array", "Task tool names."),
            arrays={"tools": _STRING_LIST},
        ),
        _tool(
            CREATE_CHANNELS,
            "Create topic channels; every teammate starts at the given subscription level and sets its own after.",
            _param("names", "array", "Channel handles."),
            _param("description", "string", "What the channels are for.", required=False),
            _param("level", "string", "The starting subscription level (default full).", required=False, enum=_LEVELS),
            arrays={"names": _STRING_LIST},
        ),
        _tool(
            POST,
            "Post to a channel. The receipt counts the teammates it reached in full, in preview and not at all (muted); "
            "@name reaches a teammate in full whatever its level.",
            _param("channel", "string", "The channel."),
            _param("content", "string", "The post."),
            _ATTACHMENTS,
            arrays={"attachments": _STRING_LIST},
        ),
        _tool(LIST_CHANNELS, "List the channels with your level and unread posts, and every agent's trace channel."),
        _tool(
            VIEW_CHANNEL,
            "Read posts from a cursor (default: your first unread). A teammate's handle, or self, reads that agent's "
            "full trace.",
            _param("channel", "string", "A channel, an agent's handle or self."),
            _param("cursor", "integer", "The first post or trace message to read.", required=False),
            _param("limit", "integer", "At most this many (default 20, at most 50).", required=False),
        ),
        _tool(
            SEARCH,
            "Find the posts holding a text, matched case-insensitively, in one channel or all of them.",
            _param("text", "string", "The text to find."),
            _param("channel", "string", "Search only this channel.", required=False),
        ),
        _tool(
            SUBSCRIBE,
            "Set your level for a channel: full delivers each post verbatim at your next turn, light a snippet and a "
            "pointer, muted nothing (an @-mention still reaches you).",
            _param("channel", "string", "The channel."),
            _param("level", "string", "Your level.", enum=_LEVELS),
        ),
        _tool(
            REACT,
            "Toggle a reaction on a post; its author is notified.",
            _param("channel", "string", "The channel."),
            _param("post_id", "integer", "The post."),
            _param("emoji", "string", "The reaction."),
        ),
        _tool(
            SEND,
            "Send a private message; it reaches the recipient at its next turn.",
            _param("to", "string", "The recipient's handle."),
            _param("content", "string", "The message."),
            _ATTACHMENTS,
            arrays={"attachments": _STRING_LIST},
        ),
        _tool(WAIT, "Wait for a message, mention or report; returns what arrived. Waiting costs no time."),
        _tool(
            REPORT,
            "File a structured report to the CEO; you keep working.",
            _param("status", "string", "Where your work stands.", enum=list(REPORT_STATUSES)),
            _param("summary", "string", "What you found or built."),
            _param("artifacts", "array", "Archive paths of your results.", required=False),
            arrays={"artifacts": _STRING_LIST},
        ),
        _tool(LIST_ARCHIVE, "List the archive's documents."),
        _tool(VIEW_ARCHIVE, "Read an archive document.", _param("path", "string", "Its path.")),
        _tool(
            WRITE_ARCHIVE,
            "Create or replace an archive document.",
            _param("path", "string", "Its path, such as notes/results.md."),
            _param("content", "string", "The document."),
        ),
        _tool(
            EDIT_ARCHIVE,
            "Replace a passage of an archive document that occurs in it exactly once.",
            _param("path", "string", "Its path."),
            _param("old_text", "string", "The passage to replace."),
            _param("new_text", "string", "Its replacement."),
        ),
        _tool(
            MOVE_ARCHIVE,
            "Move or rename an archive document.",
            _param("source", "string", "Its path."),
            _param("destination", "string", "The new path."),
        ),
        _tool(
            TODO,
            "Replace your private todo list; no teammate sees it.",
            _param("todos", "array", "Items with content and status."),
            arrays={"todos": _TODO_LIST},
        ),
    )
}

_ARCHIVE_TOOLS = (LIST_ARCHIVE, VIEW_ARCHIVE, WRITE_ARCHIVE, EDIT_ARCHIVE, MOVE_ARCHIVE)
_MESSAGING_TOOLS = (LIST_CHANNELS, VIEW_CHANNEL, SEARCH, SUBSCRIBE, REACT, POST, SEND, WAIT)
_CEO_TOOLS = (ENTER_PLAN_MODE, WRITE_PLAN, HIRE, FIRE, UPDATE_TOOLS, CREATE_CHANNELS, *_MESSAGING_TOOLS)
_PLAN_MODE_TOOLS = (WRITE_PLAN, EXIT_PLAN_MODE, HIRE, CREATE_CHANNELS, *_ARCHIVE_TOOLS, TODO)
_SPECIALIST_TOOLS = (*_MESSAGING_TOOLS, REPORT, *_ARCHIVE_TOOLS, TODO)
_SOLO_TOOLS = (*_ARCHIVE_TOOLS, TODO)


def held_tool_names(*, ceo: bool, budget: int, plan_mode: bool, reviewing: bool) -> tuple[str, ...]:
    """The organization tools an agent holds: a solo agent the archive and its todo list, the CEO in plan mode its
    planning tools, and after the task ends only the release that carries the exit reviews."""
    if reviewing:
        return (FIRE,) if ceo else ()
    if budget == 0:
        return _SOLO_TOOLS
    if not ceo:
        return _SPECIALIST_TOOLS
    return _PLAN_MODE_TOOLS if plan_mode else (*_CEO_TOOLS, *_ARCHIVE_TOOLS, TODO)


def tool_schemas(names: tuple[str, ...], task_tools: Sequence[str]) -> list[dict[str, Any]]:
    """The schemas of ``names``. The hire's and the tool update's ``tools`` list the task's own tools by name, since
    the CEO plans before it holds them; a hire for a task without tools takes no ``tools`` at all."""
    return [
        _granting(ORGANIZATION_TOOLS[name].to_openai_schema(), sorted(task_tools))
        if name in _GRANTING_TOOLS
        else ORGANIZATION_TOOLS[name].to_openai_schema()
        for name in names
    ]


_GRANTING_TOOLS = frozenset({HIRE, UPDATE_TOOLS})


def _granting(schema: dict[str, Any], task_tools: list[str]) -> dict[str, Any]:
    schema = copy.deepcopy(schema)  # the tool's own input_schema is shared by every call
    parameters = schema["function"]["parameters"]
    if task_tools:
        parameters["properties"]["tools"]["items"] = {"type": "string", "enum": task_tools}
    elif "tools" in parameters.get("required", ()):
        parameters["properties"]["tools"]["maxItems"] = 0
    else:
        del parameters["properties"]["tools"]
    return schema
