"""What organization agents read from the harness: the CEO's, a specialist's and a solo agent's mandates, and the
notices the harness itself delivers. Every text states facts and the actions open, since agents train on them."""

from collections.abc import Sequence

REVIEW_CATEGORIES = ("exceeded", "met", "partial", "missed")

_MESSAGING = (
    "Coordinate through the message board: topic channels (PostToChannel, ViewChannelMessages, "
    "SetChannelSubscription), direct messages (SendMessage) and the archive of shared documents (WriteToArchive, "
    "ViewArchiveFile). A message reaches its recipient at the recipient's next turn; WaitForMessages waits for one and "
    "costs no time. Every agent's full trace is readable as a channel named after it, yours as self."
)
_DEADLINE = (
    "The organization is scored on what it delivers within {cap} of working time. A model call takes time in proportion "
    "to the tokens it reads and writes, a tool call the time it runs; specialists working at once spend that time in "
    "parallel."
)
_CEO = (
    "You are the CEO of an organization of AI agents working on the task below. Every agent runs the same model; a "
    "specialist knows only its role, its briefing and what it reads.\n\n"
    "You start in plan mode: write the plan (WritePlan), hire specialists (HireOrgAgent, at most {budget} on the team "
    "at a time) and create channels (CreateChannels). ExitOrgPlanMode starts the hires; you can hire, fire and replan "
    "later.\n\n"
    f"{_MESSAGING}\n\n{_DEADLINE}\n\n"
    "When the answer is ready, reply with it as a plain message without tool calls: that message is the organization's "
    "answer and ends the task. You then fire each remaining specialist with an exit review."
)
_SPECIALIST = (
    "You are {name}, a specialist in an organization of AI agents, hired by the CEO as {role}.\n\n"
    "Your role: {description}\n\n"
    f"{_MESSAGING} ReportToCEO files a structured report and leaves you working; plan.md in the archive holds the CEO's "
    "plan where one was written.\n\n"
    f"{_DEADLINE}\n\n"
    "Only the CEO's final message answers the task. A plain message without tool calls ends your turn until a new "
    "message reaches you."
)
_SOLO = (
    "You work alone on the task below.\n\n"
    f"{_DEADLINE}\n\n"
    "When the answer is ready, reply with it as a plain message without tool calls: that message is your answer and "
    "ends the task."
)

EMPTY_TURN_NOTE = (
    "Your previous turn ended without a tool call or a message (a call written inside your reasoning is not run), so "
    "nothing happened. Make your next tool call, or write your message."
)
CUT_TURN_NOTE = (
    "Your previous turn reached its length limit before it finished, so nothing in it was run or sent. Make your next "
    "tool call, or write your message."
)
NOT_RUN_ENDED = "Not run: the organization's task has ended."
NOT_RUN_FIRED = "Not run: you have left the organization."
NOT_RUN_PAST_DEADLINE = "Not run: the turn finished past the organization's deadline."
REVIEW_REMINDER = "Fire each remaining specialist with FireOrgAgent and an exit review before the episode ends."


def _duration(seconds: float) -> str:
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes = rest // 60
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def _with_task_instructions(mandate: str, task_instructions: str | None) -> str:
    return f"{mandate}\n\n# Task instructions\n\n{task_instructions}" if task_instructions else mandate


def ceo_mandate(budget: int, time_cap_seconds: float, task_instructions: str | None) -> str:
    mandate = (_CEO if budget else _SOLO).format(budget=budget, cap=_duration(time_cap_seconds))
    return _with_task_instructions(mandate, task_instructions)


def specialist_mandate(
    name: str, role: str, description: str, time_cap_seconds: float, task_instructions: str | None
) -> str:
    mandate = _SPECIALIST.format(name=name, role=role, description=description, cap=_duration(time_cap_seconds))
    return _with_task_instructions(mandate, task_instructions)


def specialist_briefing(task_statement: str) -> str:
    return f"The organization's task:\n\n{task_statement}"


def review_notice(reason: str, remaining: Sequence[str]) -> str:
    return (
        f"The task has ended ({reason}). Fire each remaining specialist with FireOrgAgent and an exit review: what it "
        f"delivered, its shortfalls, a category ({', '.join(REVIEW_CATEGORIES)}) and a score from 0 to 10. Remaining: "
        f"{', '.join(remaining)}."
    )


def quiescence_marker(turns_unseen: dict[str, tuple[int, str]]) -> str:
    """``turns_unseen``: per specialist, its turns since the CEO's last marker and its state, so a silently working
    teammate reads apart from an idle one."""
    peers = "; ".join(f"{name}: {turns} turns ({state})" for name, (turns, state) in turns_unseen.items())
    return f"No specialist is working and no message is on its way. Turns since your last look: {peers or 'no team'}."


def updates(texts: Sequence[str]) -> str:
    return "[Organization updates]\n" + "\n".join(f"- {text}" for text in texts)
