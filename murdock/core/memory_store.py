"""What the assistants remember: notes, skills, and how they talk.

Four kinds of short entries in one table:

* ``note``: a fact, about one person or (without a person) the household;
* ``style``: how one person wants to be talked to;
* ``character``: a trait an assistant has taken on, one set per assistant;
* ``skill``: instructions for something that comes up again. The prompt only
  lists its name and cue, the text is fetched when it is needed.

Everything is small on purpose. What an assistant knows goes into its prompt,
and every line there costs time on every answer, so the limits below are part
of the design: an assistant that wants to add to a full list has to replace
something.

Nothing disappears at once. A replaced or deleted entry can be brought back
for ``KEEP_DELETED_DAYS``.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from threading import RLock
from typing import Any, Dict, Iterable, List, Optional

_LOGGER = logging.getLogger("murdock.memory")

NOTE, STYLE, CHARACTER, SKILL = "note", "style", "character", "skill"
KINDS = (NOTE, STYLE, CHARACTER, SKILL)

#: Where an entry came from: somebody asked for it, the assistant worked it
#: out from conversations, or it was typed into the web interface.
TOLD, LEARNED, MANUAL = "told", "learned", "manual"

ACTIVE, SUGGESTED = "active", "suggested"

#: The longest text of an entry, in characters.
MAX_TEXT = {NOTE: 240, STYLE: 160, CHARACTER: 160, SKILL: 1200}
MAX_TITLE = 40
MAX_CUE = 90
#: How many entries one owner may have: a person, the household, an assistant.
MAX_ENTRIES = {NOTE: 150, STYLE: 8, CHARACTER: 8, SKILL: 24}

KEEP_DELETED_DAYS = 30
KEEP_TURNS_DAYS = 7
#: A conversation is only kept to learn from, never as a log.
MAX_TURNS = 200
MAX_TURN_TEXT = 600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    speaker_id INTEGER REFERENCES speakers(id) ON DELETE CASCADE,
    agent TEXT,
    title TEXT,
    cue TEXT,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active',
    pinned INTEGER NOT NULL DEFAULT 0,
    uses INTEGER NOT NULL DEFAULT 0,
    used_at REAL,
    replaces INTEGER,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    deleted_at REAL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_memory_owner ON memory_entries(kind, speaker_id);

-- Who wants to be remembered. Nobody is until it is switched on.
CREATE TABLE IF NOT EXISTS memory_people (
    speaker_id INTEGER PRIMARY KEY REFERENCES speakers(id) ON DELETE CASCADE,
    enabled INTEGER NOT NULL DEFAULT 0
);

-- The assistants that have asked for their memory, and what they are called.
CREATE TABLE IF NOT EXISTS memory_agents (
    agent TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    seen_at REAL NOT NULL
);

-- Conversations waiting to be learned from, deleted right afterwards.
CREATE TABLE IF NOT EXISTS memory_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    agent TEXT NOT NULL,
    asked TEXT NOT NULL,
    answered TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class MemoryFull(ValueError):
    """The owner has as many entries of this kind as fit."""


@dataclass
class Entry:
    id: int
    kind: str
    speaker_id: Optional[int]
    agent: Optional[str]
    title: Optional[str]
    cue: Optional[str]
    text: str
    source: str
    state: str
    pinned: bool
    uses: int
    used_at: Optional[float]
    replaces: Optional[int]
    created_at: float
    updated_at: float
    deleted_at: Optional[float]
    #: Only notes end by themselves, at the end of a day.
    expires_at: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def last_touched(self) -> float:
        return max(self.updated_at, self.used_at or 0.0)

    @property
    def sentence(self) -> str:
        """The text, with its last day where it has one."""
        if not self.expires_at:
            return self.text
        return f"{self.text} (bis {datetime.fromtimestamp(self.expires_at):%d.%m.})"


def _entry(row: sqlite3.Row) -> Entry:
    data = dict(row)
    data["pinned"] = bool(data["pinned"])
    return Entry(**data)


def one_line(text: Any, limit: int) -> str:
    """A text without line breaks, cut at a word where it is too long."""
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(flat) <= limit:
        return flat
    return flat[:limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def end_of(day: Any) -> float:
    """When a note ends that is good up to this day, "2027-01-31"."""
    try:
        last = date.fromisoformat(str(day).strip()[:10])
    except ValueError as exc:
        raise ValueError("until: a day like 2027-01-31") from exc
    ends = datetime(last.year, last.month, last.day) + timedelta(days=1)
    if ends <= datetime.now():
        raise ValueError("until: that day is over")
    return ends.timestamp() - 1


def several_lines(text: Any, limit: int) -> str:
    """A skill's text: its line breaks stay, blank lines go."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in str(text or "").splitlines()]
    return "\n".join(line for line in lines if line)[:limit].rstrip()


# --- Searching ---------------------------------------------------------------
#
# A few hundred short entries are searched in well under a millisecond without
# an index, and this way a part of a German compound counts as a hit.

def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("ß", "ss"))
    return "".join(c for c in text if not unicodedata.combining(c))


_SMALL_WORDS = frozenset(_fold(w) for w in (
    "der die das den dem des ein eine einen einem einer und oder aber ich du er sie es wir ihr "
    "mir mich dir dich ihm ihn uns euch mein meine dein deine sein seine ist sind war hat habe "
    "haben wird werden was wer wie wo wann warum welche welcher welches von vom zu zum zur in im "
    "an am auf aus bei mit nach fur über uber unter dass nicht kein keine noch schon auch nur "
    "the a an of to for and or is are was were my your his her our what who when where how"
).split())


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", _fold(text))
            if w not in _SMALL_WORDS and (len(w) > 1 or w.isdigit())]


def _stem(word: str) -> str:
    """Enough to find "Allergien" with "Allergie"."""
    for ending in ("innen", "ungen", "ern", "en", "er", "es", "em", "e", "n", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


def _hit(wanted: str, word: str) -> float:
    if wanted == word:
        return 1.0
    a, b = _stem(wanted), _stem(word)
    if a == b:
        return 0.9
    short, long = sorted((a, b), key=len)
    return 0.6 if len(short) >= 4 and short in long else 0.0


def search(entries: Iterable[Entry], query: str, limit: int = 6) -> List[Entry]:
    """The entries that answer ``query`` best, rare words counting more."""
    wanted = list(dict.fromkeys(_words(query)))
    if not wanted:
        return []
    found = []
    for entry in entries:
        words = set(_words(f"{entry.title or ''} {entry.cue or ''} {entry.text}"))
        found.append((entry, [max((_hit(q, w) for w in words), default=0.0) for q in wanted]))
    weight = [
        math.log(1 + len(found) / (1 + sum(1 for _, hits in found if hits[i])))
        for i in range(len(wanted))
    ]
    scored = [(sum(h * w for h, w in zip(hits, weight)), entry)
              for entry, hits in found if any(hits)]
    scored.sort(key=lambda s: (-s[0], not s[1].pinned, -s[1].last_touched))
    return [entry for _, entry in scored[:limit]]


class MemoryStore:
    """Thread-safe access to everything the assistants remember."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._lock = RLock()
        with self._lock:
            conn.executescript(_SCHEMA)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(memory_entries)")}
            if "expires_at" not in columns:
                conn.execute("ALTER TABLE memory_entries ADD COLUMN expires_at REAL")
            conn.commit()

    # --- Entries -------------------------------------------------------------

    def entries(
        self, kind: Optional[str] = None, *, state: str = ACTIVE, deleted: bool = False,
    ) -> List[Entry]:
        """All entries of a kind, oldest first."""
        sql = ("SELECT * FROM memory_entries WHERE deleted_at IS "
               + ("NOT NULL" if deleted else "NULL"))
        params: list = []
        if not deleted:
            sql += " AND state = ? AND (expires_at IS NULL OR expires_at > ?)"
            params += [state, time.time()]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        with self._lock:
            return [_entry(r) for r in self.conn.execute(sql + " ORDER BY id", params)]

    def get(self, entry_id: int) -> Optional[Entry]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM memory_entries WHERE id = ?", (entry_id,)).fetchone()
        return _entry(row) if row else None

    def add(
        self, kind: str, text: str, *, speaker_id: Optional[int] = None,
        agent: Optional[str] = None, title: Optional[str] = None, cue: Optional[str] = None,
        source: str = MANUAL, state: str = ACTIVE,
        replaces: Optional[int] = None, pinned: bool = False,
        expires_at: Optional[float] = None,
    ) -> Entry:
        """Store an entry, in place of ``replaces`` if that is given.

        A skill replaces the one of the same name. The same text twice is
        kept once. Raises :class:`MemoryFull` when there is no room.
        """
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if kind == STYLE and speaker_id is None:
            raise ValueError("whose style?")
        if kind == CHARACTER and not agent:
            raise ValueError("whose character?")
        # A skill keeps its lines, they are often steps.
        text = (several_lines if kind == SKILL else one_line)(text, MAX_TEXT[kind])
        if not text:
            raise ValueError("empty")
        title = one_line(title, MAX_TITLE) or None
        cue = one_line(cue, MAX_CUE) or None
        if kind == SKILL and not title:
            raise ValueError("a skill needs a name")
        if kind != CHARACTER:
            agent = None
        if kind in (SKILL, CHARACTER):
            speaker_id = None
        if kind != NOTE:
            expires_at = None
        now = time.time()
        with self._lock:
            old = self.get(replaces) if replaces else None
            if old is not None and (old.deleted_at or old.kind != kind
                                    or old.speaker_id != speaker_id or old.agent != agent):
                old = None
            peers = [e for e in self.entries(kind)
                     if e.speaker_id == speaker_id and e.agent == agent]
            if kind == SKILL and old is None:
                old = next((e for e in peers if _fold(e.title or "") == _fold(title)), None)
            waiting = [] if state == ACTIVE else [
                e for e in self.entries(kind, state=state)
                if e.speaker_id == speaker_id and e.agent == agent]
            same = next((e for e in peers + waiting if _fold(e.text) == _fold(text)
                         and (e.title, e.cue) == (title, cue)), None)
            if same is not None:
                if (state == ACTIVE == same.state and source != LEARNED
                        and same.expires_at != expires_at):
                    # Said again, and for how long it holds is news.
                    self.conn.execute(
                        "UPDATE memory_entries SET expires_at = ?, updated_at = ? WHERE id = ?",
                        (expires_at, now, same.id))
                    self.conn.commit()
                    return self.get(same.id)
                return same
            if state == ACTIVE and len(peers) - (old is not None) >= MAX_ENTRIES[kind]:
                self._make_room(peers, kind)
            if old is not None and state == ACTIVE:
                pinned = pinned or old.pinned
                self.conn.execute("UPDATE memory_entries SET deleted_at = ? WHERE id = ?",
                                  (now, old.id))
            cur = self.conn.execute(
                "INSERT INTO memory_entries(kind, speaker_id, agent, title, cue, text, source, "
                "state, pinned, replaces, created_at, updated_at, expires_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, speaker_id, agent, title, cue, text, source,
                 state, int(pinned),
                 old.id if old else None, now, now, expires_at))
            self.conn.commit()
            return self.get(cur.lastrowid)

    def _make_room(self, peers: List[Entry], kind: str) -> None:
        """Let go of what was learned and never asked for. What somebody
        said or typed in is theirs to delete."""
        spare = [e for e in peers if e.source == LEARNED and not e.pinned and not e.uses]
        if not spare:
            raise MemoryFull(kind)
        self.delete(min(spare, key=lambda e: e.last_touched).id)

    def update(self, entry_id: int, **changes: Any) -> Entry:
        """Edit an entry in the web interface. What is edited by hand counts
        as typed in from then on, so learning leaves it alone."""
        with self._lock:
            entry = self.get(entry_id)
            if entry is None or entry.deleted_at:
                raise KeyError(entry_id)
            fields: Dict[str, Any] = {}
            if changes.get("text") is not None:
                fields["text"] = (several_lines if entry.kind == SKILL else one_line)(
                    changes["text"], MAX_TEXT[entry.kind])
                if not fields["text"]:
                    raise ValueError("empty")
            if changes.get("title") is not None and entry.kind == SKILL:
                fields["title"] = one_line(changes["title"], MAX_TITLE)
                if not fields["title"]:
                    raise ValueError("a skill needs a name")
            if changes.get("cue") is not None and entry.kind == SKILL:
                fields["cue"] = one_line(changes["cue"], MAX_CUE) or None
            if changes.get("until") is not None and entry.kind == NOTE:
                # An empty day: for good.
                fields["expires_at"] = end_of(changes["until"]) if changes["until"] else None
            if fields:
                fields["source"] = MANUAL
                fields["updated_at"] = time.time()
            if changes.get("pinned") is not None:
                fields["pinned"] = int(bool(changes["pinned"]))
            if fields:
                # Column names come from the literals above, never from a caller.
                self.conn.execute(
                    f"UPDATE memory_entries SET {', '.join(f'{k} = ?' for k in fields)} "
                    "WHERE id = ?", (*fields.values(), entry_id))
                self.conn.commit()
            return self.get(entry_id)

    def accept(self, entry_id: int) -> Entry:
        """Turn a suggestion into an entry."""
        with self._lock:
            s = self.get(entry_id)
            if s is None or s.deleted_at or s.state != SUGGESTED:
                raise KeyError(entry_id)
            entry = self.add(s.kind, s.text, speaker_id=s.speaker_id, agent=s.agent,
                             title=s.title, cue=s.cue, source=s.source,
                             replaces=s.replaces, expires_at=s.expires_at)
            self.conn.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            self.conn.commit()
            return entry

    def delete(self, entry_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE memory_entries SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL",
                (time.time(), entry_id))
            self.conn.commit()
            return cur.rowcount > 0

    def restore(self, entry_id: int) -> Entry:
        """Bring a deleted entry back; what had replaced it goes instead."""
        with self._lock:
            entry = self.get(entry_id)
            if entry is None or not entry.deleted_at:
                raise KeyError(entry_id)
            successor = next((e for e in self.entries(entry.kind) if e.replaces == entry_id), None)
            peers = [e for e in self.entries(entry.kind)
                     if e.speaker_id == entry.speaker_id and e.agent == entry.agent]
            if successor is None and len(peers) >= MAX_ENTRIES[entry.kind]:
                raise MemoryFull(entry.kind)
            if successor is not None:
                self.delete(successor.id)
            # One whose time was up is wanted after all, so it stays.
            self.conn.execute(
                "UPDATE memory_entries SET deleted_at = NULL, state = ?, expires_at = "
                "CASE WHEN expires_at > ? THEN expires_at END WHERE id = ?",
                (ACTIVE, time.time(), entry_id))
            self.conn.commit()
            return self.get(entry_id)

    def erase(self, entry_id: int) -> bool:
        """Delete for good, without the days of grace."""
        with self._lock:
            cur = self.conn.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
            self.conn.commit()
            return cur.rowcount > 0

    def mark_used(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if not ids:
            return
        with self._lock:
            self.conn.executemany(
                "UPDATE memory_entries SET uses = uses + 1, used_at = ? WHERE id = ?",
                [(time.time(), i) for i in ids])
            self.conn.commit()

    # --- People and assistants -------------------------------------------------

    def people(self) -> Dict[int, bool]:
        with self._lock:
            return {r["speaker_id"]: bool(r["enabled"])
                    for r in self.conn.execute("SELECT speaker_id, enabled FROM memory_people")}

    def set_person(self, speaker_id: int, enabled: bool) -> None:
        """Switch a person on or off. Off keeps what is stored, unused."""
        with self._lock:
            self.conn.execute(
                "INSERT INTO memory_people(speaker_id, enabled) VALUES(?, ?) "
                "ON CONFLICT(speaker_id) DO UPDATE SET enabled = excluded.enabled",
                (speaker_id, int(enabled)))
            if not enabled:
                self.conn.execute("DELETE FROM memory_turns WHERE speaker_id = ?", (speaker_id,))
            self.conn.commit()

    def agents(self, seen_since: float = 0.0) -> Dict[str, str]:
        with self._lock:
            return {r["agent"]: r["name"] for r in self.conn.execute(
                "SELECT agent, name FROM memory_agents WHERE seen_at >= ? "
                "ORDER BY seen_at DESC", (seen_since,))}

    def saw_agent(self, agent: str, name: str) -> None:
        with self._lock:
            row = self.conn.execute(
                "SELECT name, seen_at FROM memory_agents WHERE agent = ?", (agent,)).fetchone()
            name = one_line(name, 80) or (row["name"] if row else agent)
            # Once an hour is enough, this runs at the start of a conversation.
            if row and row["name"] == name and time.time() - row["seen_at"] < 3600:
                return
            self.conn.execute(
                "INSERT INTO memory_agents(agent, name, seen_at) VALUES(?, ?, ?) "
                "ON CONFLICT(agent) DO UPDATE SET name = excluded.name, seen_at = excluded.seen_at",
                (agent, name, time.time()))
            self.conn.commit()

    def move_character(self, source: str, target: str) -> int:
        """Give one assistant's character to another, for a change of model.
        What the other one had can be restored."""
        if source == target:
            return 0
        now = time.time()
        with self._lock:
            self.conn.execute(
                "UPDATE memory_entries SET deleted_at = ? "
                "WHERE kind = ? AND agent = ? AND deleted_at IS NULL", (now, CHARACTER, target))
            cur = self.conn.execute(
                "UPDATE memory_entries SET agent = ?, updated_at = ? "
                "WHERE kind = ? AND agent = ? AND deleted_at IS NULL",
                (target, now, CHARACTER, source))
            self.conn.commit()
            return cur.rowcount

    # --- Conversations to learn from -------------------------------------------

    def add_turn(self, speaker_id: int, agent: str, asked: str, answered: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO memory_turns(speaker_id, agent, asked, answered, created_at) "
                "VALUES(?, ?, ?, ?, ?)",
                (speaker_id, agent, one_line(asked, MAX_TURN_TEXT),
                 one_line(answered, MAX_TURN_TEXT), time.time()))
            self.conn.execute(
                "DELETE FROM memory_turns WHERE id <= "
                "(SELECT MAX(id) FROM memory_turns) - ?", (MAX_TURNS,))
            self.conn.commit()

    def turns(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM memory_turns ORDER BY id")]

    def drop_turns(self, up_to: int) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM memory_turns WHERE id <= ?", (up_to,))
            self.conn.commit()

    # --- Housekeeping ----------------------------------------------------------

    def tidy(self) -> None:
        now = time.time()
        with self._lock:
            self.conn.execute(
                "UPDATE memory_entries SET deleted_at = expires_at "
                "WHERE expires_at <= ? AND deleted_at IS NULL", (now,))
            self.conn.execute("DELETE FROM memory_entries WHERE deleted_at < ?",
                              (now - KEEP_DELETED_DAYS * 86400,))
            self.conn.execute("DELETE FROM memory_turns WHERE created_at < ?",
                              (now - KEEP_TURNS_DAYS * 86400,))
            self.conn.commit()

    def dump(self, names: Dict[int, str]) -> Dict[str, Any]:
        """For the backup. People go by name, ids differ after a restore.
        Deleted entries and waiting conversations stay out."""
        entries = []
        for state in (ACTIVE, SUGGESTED):
            for e in self.entries(state=state):
                if e.speaker_id is not None and e.speaker_id not in names:
                    continue
                entries.append({
                    "kind": e.kind, "person": names.get(e.speaker_id), "agent": e.agent,
                    "title": e.title, "cue": e.cue, "text": e.text, "source": e.source,
                    "state": e.state, "pinned": e.pinned, "expires_at": e.expires_at,
                })
        return {
            "entries": entries,
            "people": [names[i] for i, on in self.people().items() if on and i in names],
            "agents": self.agents(),
        }

    def load(self, data: Dict[str, Any], ids: Dict[str, int]) -> int:
        """Bring back a :meth:`dump`, next to what is there already."""
        count = 0
        for agent, name in (data.get("agents") or {}).items():
            self.saw_agent(str(agent), str(name))
        for name in data.get("people") or []:
            if name in ids and ids[name] not in self.people():
                self.set_person(ids[name], True)
        for raw in data.get("entries") or []:
            person = raw.get("person")
            if person is not None and person not in ids:
                continue
            try:
                self.add(
                    raw["kind"], raw["text"], speaker_id=ids.get(person), agent=raw.get("agent"),
                    title=raw.get("title"), cue=raw.get("cue"),
                    source=raw.get("source") or MANUAL,
                    state=raw.get("state") or ACTIVE, pinned=bool(raw.get("pinned")),
                    expires_at=raw.get("expires_at"))
                count += 1
            except (KeyError, ValueError) as exc:
                _LOGGER.warning("Backup: a memory entry was not restored: %s", exc)
        return count
