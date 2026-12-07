"""The organization's message board: topic channels with per-reader subscription levels and cursors, the deliveries a
post leaves in teammates' inboxes, and the archive of longer documents agents write, edit and cite. A post and a
document keep their writer's clock, so whatever an agent pulls moves its own clock forward as a delivery would."""

import re
from dataclasses import dataclass, field
from typing import Literal, get_args

from halo.environments.organizations.clock import AgentClock

SubscriptionLevel = Literal["full", "light", "muted"]
FULL, LIGHT, MUTED = get_args(SubscriptionLevel)
# An agent's or a channel's handle, which an @-mention names.
HANDLE_PATTERN = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_MENTION = re.compile(r"(?<![\w@])@([a-z][a-z0-9_-]{0,31})")
_ARCHIVE_PATH = re.compile(r"[A-Za-z0-9_.-]{1,64}(/[A-Za-z0-9_.-]{1,64}){0,7}")


class OrganizationError(ValueError):
    """A coordination call the organization refuses (an unknown channel, a hire past the budget): the caller reads the
    message as the call's error result."""


def attachment_note(paths: tuple[str, ...]) -> str:
    return f" [attached from the archive: {', '.join(paths)}]" if paths else ""


def require_handle(kind: str, name: str) -> str:
    """``name`` when it is a handle (lowercase letters, digits, ``-`` and ``_``, at most 32, a letter first), else
    :class:`OrganizationError`."""
    if not isinstance(name, str) or not HANDLE_PATTERN.fullmatch(name):
        raise OrganizationError(
            f"{kind} name {name!r} is not a handle: use lowercase letters, digits, '-' and '_' (at most 32, starting "
            "with a letter)"
        )
    return name


@dataclass(frozen=True)
class Delivery:
    """What a teammate reads at its next turn boundary, and the sender's clock at sending, which moves the reader's
    clock forward; ``None`` on a notice of the organization's own."""

    text: str
    sent_at: AgentClock | None = None


@dataclass
class Post:
    """``sent_at`` is the author's clock at posting, which a reader that pulls the post catches up to, and
    ``reacted_at`` the latest reaction's clock, which a reader of its reactions catches up to."""

    post_id: int
    author: str
    content: str
    attachments: tuple[str, ...] = ()
    sent_at: AgentClock = field(default_factory=AgentClock)
    # Emoji to the agents holding it; a second reaction with the same emoji takes it back.
    reactions: dict[str, set[str]] = field(default_factory=dict)
    reacted_at: AgentClock = field(default_factory=AgentClock)

    def render(self, channel: str) -> str:
        reactions = "".join(f" [{emoji} {len(agents)}]" for emoji, agents in sorted(self.reactions.items()))
        head = f"#{channel} post {self.post_id} from {self.author}"
        return f"{head}: {self.content}{attachment_note(self.attachments)}{reactions}"


@dataclass(frozen=True)
class Receipt:
    """How many teammates a post reached in full, in preview, and not at all (muted)."""

    full: int
    preview: int
    muted: int


@dataclass
class Channel:
    """``created_at`` is its creator's clock, which a listing of its description carries."""

    name: str
    description: str
    default_level: SubscriptionLevel
    posts: list[Post] = field(default_factory=list)
    levels: dict[str, SubscriptionLevel] = field(default_factory=dict)
    # The next post index each reader has not read.
    cursors: dict[str, int] = field(default_factory=dict)
    created_at: AgentClock = field(default_factory=AgentClock)

    def level(self, agent: str) -> SubscriptionLevel:
        return self.levels.get(agent, self.default_level)


class MessageBoard:
    """Posts keep their order; a reader reads from its cursor, so a read without one returns only what is new."""

    def __init__(self, preview_chars: int):
        self.preview_chars = preview_chars
        self.channels: dict[str, Channel] = {}

    def create_channel(
        self, name: str, description: str, level: SubscriptionLevel, created_at: AgentClock | None = None
    ) -> None:
        require_handle("channel", name)
        if name in self.channels:
            raise OrganizationError(f"channel #{name} already exists")
        self.channels[name] = Channel(name, description, level, created_at=created_at or AgentClock())

    def channel(self, name: str) -> Channel:
        channel = self.channels.get(name.removeprefix("#"))
        if channel is None:
            raise OrganizationError(f"no channel #{name}; channels: {', '.join(sorted(self.channels)) or 'none'}")
        return channel

    def post(
        self,
        name: str,
        author: str,
        content: str,
        attachments: tuple[str, ...],
        members: list[str],
        sent_at: AgentClock,
    ) -> tuple[Post, Receipt, list[tuple[str, Delivery]]]:
        """The post, its receipt and one delivery per teammate that reads it: in full, or as a snippet with a pointer
        at ``light``; an @-mention reaches its addressee in full whatever its level."""
        channel = self.channel(name)
        post = Post(len(channel.posts), author, content, attachments, sent_at)
        channel.posts.append(post)
        if channel.cursors.get(author, 0) == post.post_id:
            channel.cursors[author] = post.post_id + 1
        mentioned = set(_MENTION.findall(content))
        deliveries: list[tuple[str, Delivery]] = []
        full = preview = muted = 0
        for member in members:
            if member == author:
                continue
            level = FULL if member in mentioned else channel.level(member)
            if level == FULL:
                full += 1
                tag = " (mentions you)" if member in mentioned else ""
                deliveries.append((member, Delivery(post.render(channel.name) + tag, sent_at)))
            elif level == LIGHT:
                preview += 1
                deliveries.append((member, Delivery(self._preview(channel.name, post), sent_at)))
            else:
                muted += 1
        return post, Receipt(full, preview, muted), deliveries

    def set_level(self, name: str, agent: str, level: SubscriptionLevel) -> None:
        self.channel(name).levels[agent] = level

    def read(self, name: str, reader: str, cursor: int | None, limit: int) -> tuple[list[Post], int]:
        """At most ``limit`` posts from ``cursor`` (``None``: the reader's first unread), and the cursor past them."""
        channel = self.channel(name)
        held = channel.cursors.get(reader, 0)
        start = held if cursor is None else cursor
        if not 0 <= start <= len(channel.posts):
            raise OrganizationError(
                f"cursor {start} is outside #{channel.name}, which holds {len(channel.posts)} posts"
            )
        posts = channel.posts[start : start + limit]
        end = start + len(posts)
        channel.cursors[reader] = max(held, end)
        return posts, end

    def unread(self, name: str, reader: str) -> int:
        channel = self.channel(name)
        return len(channel.posts) - channel.cursors.get(reader, 0)

    def search(self, text: str, name: str | None) -> list[tuple[str, Post]]:
        """The posts holding ``text``, matched case-insensitively: a literal match, since Python runs a regular
        expression a model writes with no bound on its time, and the episode's loop would wait on it."""
        needle = text.casefold()
        channels = [self.channel(name)] if name is not None else list(self.channels.values())
        return [
            (channel.name, post) for channel in channels for post in channel.posts if needle in post.content.casefold()
        ]

    def react(self, name: str, post_id: int, agent: str, emoji: str, at: AgentClock) -> tuple[bool, Post]:
        """Toggle ``agent``'s ``emoji`` on the post at its clock ``at``; whether it now holds it, and the post."""
        channel = self.channel(name)
        if not 0 <= post_id < len(channel.posts):
            raise OrganizationError(f"#{channel.name} has no post {post_id}")
        post = channel.posts[post_id]
        holders = post.reactions.setdefault(emoji, set())
        added = agent not in holders
        if added:
            holders.add(agent)
        else:
            holders.discard(agent)
            if not holders:
                del post.reactions[emoji]
        if at.seconds > post.reacted_at.seconds:
            post.reacted_at = at
        return added, post

    def _preview(self, channel: str, post: Post) -> str:
        snippet = post.content[: self.preview_chars]
        more = "…" if len(post.content) > self.preview_chars else ""
        return (
            f"#{channel} post {post.post_id} from {post.author} (preview): {snippet}{more} — read it in full with "
            f'ViewChannelMessages(channel="{channel}", cursor={post.post_id})'
        )


@dataclass(frozen=True)
class Document:
    """An archive document and its last writer's clock, which a reader catches up to."""

    content: str
    written_at: AgentClock


class Archive:
    """The organization's markdown documents by path: plans, notes and results teammates read and cite."""

    def __init__(self):
        self.documents: dict[str, Document] = {}

    def view(self, path: str) -> Document:
        document = self.documents.get(path)
        if document is None:
            listed = ", ".join(sorted(self.documents)) or "none"
            raise OrganizationError(f"the archive holds no {path!r}; documents: {listed}")
        return document

    def write(self, path: str, content: str, written_at: AgentClock) -> bool:
        """Whether ``path`` is new; an existing document is replaced."""
        created = self._require_path(path) not in self.documents
        self.documents[path] = Document(content, written_at)
        return created

    def edit(self, path: str, old: str, new: str, written_at: AgentClock) -> None:
        content = self.view(path).content
        count = content.count(old) if old else 0
        if count != 1:
            raise OrganizationError(
                f"the text to replace occurs {count} times in {path!r}; give a passage that occurs exactly once"
            )
        self.documents[path] = Document(content.replace(old, new, 1), written_at)

    def move(self, source: str, destination: str) -> None:
        document = self.view(source)
        if self._require_path(destination) in self.documents:
            raise OrganizationError(f"the archive already holds {destination!r}")
        del self.documents[source]
        self.documents[destination] = document

    def require_attachments(self, paths: list[str] | None) -> tuple[str, ...]:
        """The paths as a tuple, every one a document the archive holds."""
        for path in paths or ():
            self.view(path)
        return tuple(paths or ())

    @staticmethod
    def _require_path(path: str) -> str:
        if not isinstance(path, str) or not _ARCHIVE_PATH.fullmatch(path) or ".." in path.split("/"):
            raise OrganizationError(
                f"archive path {path!r} is malformed: use '/'-separated names of letters, digits, '.', '-' and '_'"
            )
        return path
