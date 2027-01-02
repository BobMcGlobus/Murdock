"""A daily look at how well everything works.

Once a day the last 24 hours are compared with the week before: wake words
that fired for nothing, commands nobody was recognised for, speech-to-text
that failed or got slow. Fixed rules decide what stands out, so the result is
the same every time and costs nothing.

If that is switched on, Murdock's own AI then puts it into words. It is given
the figures and what the rules found, never what was said.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from datetime import datetime
from threading import RLock
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

from murdock.core import recognition_log as log
from murdock.core.board import MAINTAINER, MURDOCK
from murdock.core.db import get_setting, set_setting
from murdock.core.memory_store import one_line, several_lines

if TYPE_CHECKING:
    from murdock.core.context import AppContext

_LOGGER = logging.getLogger("murdock.health")

OFF, FIGURES, WORDS = "off", "figures", "words"
MODES = (OFF, FIGURES, WORDS)

DAY = 86400
#: What is usual is taken from this many days before.
USUAL_DAYS = 7
#: The report is there in the morning.
FROM_HOUR = 7
CHECK_EVERY_SECONDS = 900
KEEP_REPORTS = 30
MAX_SUMMARY = 700

NOTE, WARN = "note", "warn"

#: What the findings that need looking at are called in a message.
_NAMES = {
    "for_nothing": "Fehlalarme", "missed": "abgelehnte echte Rufe",
    "unchecked": "ungeprüfte Rufe", "nothing_said": "Befehle ohne Text",
    "engine_errors": "Ausfälle bei Sprache zu Text", "engine_slow": "langsame Sprache zu Text",
    "answers_slow": "lange Wartezeit", "audio_lost": "unvollständige Aufnahmen",
    "blocked": "Murdock war blockiert", "learning_failed": "Pflege des Gedächtnisses",
}
_MESSAGE = "Gesundheitscheck: "

_RECOGNISED = {log.OUTCOME_MATCH}
_NOT_RECOGNISED = {
    log.OUTCOME_UNKNOWN_FORWARDED, log.OUTCOME_UNCERTAIN_FORWARDED,
    log.OUTCOME_BLOCKED_UNCERTAIN, log.OUTCOME_BLOCKED_NO_MATCH}
_NOTHING_SAID = {log.OUTCOME_EMPTY, log.OUTCOME_NO_SPEECH}

#: Below this share of the audio, some of it was lost on the way.
_AUDIO_SHARE = 80.0
_BLOCKED_MS = 500.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS health_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    report TEXT NOT NULL
);
"""

_INSTRUCTIONS = """\
Du prüfst, wie gut die Sprachsteuerung eines Haushalts läuft. Unten stehen Messwerte der letzten \
24 Stunden (today), die der sieben Tage davor (before, Summen über sieben Tage) und was feste \
Regeln auffällig fanden (findings).

Schreib der Person, die hier wohnt, höchstens drei kurze Sätze auf Deutsch: ob es gut läuft, was \
auffällt und was sie tun könnte. Alltagssprache, keine Feldnamen. Nur, was die Zahlen hergeben. \
Wenige Ereignisse sind noch kein Muster. Ist nichts auffällig, reicht ein Satz.

Bedeutung: wake_words sind Auslösungen durch ein Aktivierungswort; for_nothing davon wurden \
durchgelassen, obwohl niemand etwas wollte; stopped wurden als Fehlalarm abgelehnt; missed waren \
echte Rufe, die abgelehnt wurden. nothing_said sind Läufe ohne verständlichen Befehl. answer_ms \
ist die Wartezeit vom Ende des Satzes bis zum fertigen Text. Hilft bei schlechter \
Personenerkennung an einem Gerät: unter Personen die Stimme dort anlernen.

{data}
"""


def _percentile(values: List[float], share: float) -> Optional[int]:
    if not values:
        return None
    values = sorted(values)
    at = (len(values) - 1) * share
    low = int(at)
    high = min(low + 1, len(values) - 1)
    return round(values[low] + (values[high] - values[low]) * (at - low))


def _spread(values: List[float]) -> Dict[str, Optional[int]]:
    return {"p50": _percentile(values, 0.5), "p95": _percentile(values, 0.95)}


def summarise_commands(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Figures for a list of recognition events."""
    rooms: Dict[str, Counter] = {}
    engines: Dict[str, Dict[str, Any]] = {}
    answers: List[float] = []
    total: Counter = Counter()
    for row in rows:
        outcome = row["outcome"]
        if outcome in (log.OUTCOME_TRAINING, log.OUTCOME_FALSE_WAKE, log.OUTCOME_CANCELLED):
            continue    # the wake words count these
        what = ("recognised" if outcome in _RECOGNISED else
                "not_recognised" if outcome in _NOT_RECOGNISED else
                "nothing_said" if outcome in _NOTHING_SAID else "other")
        total["commands"] += 1
        total[what] += 1
        room = rooms.setdefault(row["satellite_id"] or "", Counter())
        room["commands"] += 1
        room[what] += 1
        try:
            timing = json.loads(row["transcript_timing"] or "{}")
        except ValueError:
            continue
        if not isinstance(timing, dict):
            continue
        if what != "nothing_said" and timing.get("answer_ms") is not None:
            answers.append(float(timing["answer_ms"]))
        total["rescued"] += bool(timing.get("rescued_by"))
        total["audio_lost"] += (timing.get("delivery_pct") or 100.0) < _AUDIO_SHARE
        total["blocked"] += (timing.get("loop_lag_ms") or 0.0) >= _BLOCKED_MS
        if name := timing.get("main_engine"):
            engine = engines.setdefault(name, {"n": 0, "errors": 0, "ms": []})
            engine["n"] += 1
            engine["errors"] += bool(timing.get("main_error"))
            if timing.get("main_ms") is not None and not timing.get("main_error"):
                engine["ms"].append(float(timing["main_ms"]))
    counts = ("commands", "recognised", "not_recognised", "nothing_said")
    return {
        **{k: total[k] for k in (*counts, "rescued", "audio_lost", "blocked")},
        "answer_ms": _spread(answers),
        "satellites": {sat: {k: c[k] for k in counts} for sat, c in rooms.items()},
        "engines": {name: {"n": e["n"], "errors": e["errors"], **_spread(e["ms"])}
                    for name, e in engines.items()},
    }


def summarise_wake_words(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Figures for a list of wake word runs."""
    words: Dict[str, Counter] = {}
    for row in rows:
        word = row.get("wake_word")
        if not word or row.get("training"):
            continue
        counts = words.setdefault(str(word), Counter())
        counts["fired"] += 1
        verdict, label = row.get("verdict"), row.get("label")
        if verdict == "rejected":
            # Nobody marks most of them, and a wake word refused by mistake
            # is the rare case.
            counts["missed" if label == "wake" else "stopped"] += 1
        elif label == "false" or (not label and row.get("endpoint") == "no_speech"):
            counts["for_nothing"] += 1
        if verdict not in ("accepted", "rejected"):
            counts["unchecked"] += 1
    keys = ("fired", "stopped", "for_nothing", "missed", "unchecked")
    return {word: {k: c[k] for k in keys} for word, c in words.items()}


def find(today: Dict[str, Any], before: Dict[str, Any], days: float) -> List[Dict[str, Any]]:
    """What stands out, by fixed rules. ``days`` is how long ``before`` was.

    Each finding is a key the web interface has words for, a level, and the
    numbers that go with it.
    """
    found: List[Dict[str, Any]] = []

    def note(key: str, level: str, **facts: Any) -> None:
        found.append({"key": key, "level": level, **facts})

    def usual(value: float) -> float:
        return round(value / days, 1) if days else 0.0

    for word, n in today["wake_words"].items():
        was = before["wake_words"].get(word) or Counter()
        often = usual(was["for_nothing"])
        if n["for_nothing"] >= 3 and n["for_nothing"] > 2 * often:
            note("for_nothing", WARN, word=word, n=n["for_nothing"], usual=often)
        if n["missed"] >= 2:
            note("missed", WARN, word=word, n=n["missed"])
        if n["unchecked"] >= 3 and n["unchecked"] >= 0.2 * n["fired"]:
            note("unchecked", WARN, word=word, n=n["unchecked"], of=n["fired"])

    n = today["commands"]
    if today["nothing_said"] >= 5 and today["nothing_said"] >= 0.25 * n:
        note("nothing_said", WARN, n=today["nothing_said"], of=n,
             usual=usual(before["nothing_said"]))
    for sat in sorted({*today["satellites"], *before["satellites"]}):
        # One day has too few commands at most satellites to tell.
        both = Counter(today["satellites"].get(sat)) + Counter(before["satellites"].get(sat))
        heard = both["recognised"] + both["not_recognised"]
        if sat and heard >= 10 and both["recognised"] < 0.4 * heard:
            note("not_recognised", NOTE, satellite=sat, n=both["recognised"], of=heard)

    for name, e in today["engines"].items():
        was = before["engines"].get(name) or {}
        if e["errors"] >= 3 or (e["errors"] and e["errors"] >= 0.2 * e["n"] and e["n"] >= 5):
            note("engine_errors", WARN, engine=name, n=e["errors"], of=e["n"])
        if _slower(e, was, e["n"], 2500):
            note("engine_slow", WARN, engine=name, ms=e["p95"], usual=was.get("p95"))
    if today["rescued"] >= 3 and today["rescued"] >= 0.2 * n:
        note("rescued", NOTE, n=today["rescued"], of=n)
    if _slower(today["answer_ms"], before["answer_ms"], n, 3000):
        note("answers_slow", WARN, ms=today["answer_ms"]["p95"],
             usual=before["answer_ms"].get("p95"))
    if today["audio_lost"] >= 3:
        note("audio_lost", WARN, n=today["audio_lost"], of=n)
    if today["blocked"] >= 2:
        note("blocked", WARN, n=today["blocked"])
    return found


def _slower(now: Dict[str, Any], was: Dict[str, Any], n: int, limit: int) -> bool:
    """Slow in itself, or clearly slower than it used to be."""
    if n < 5 or now.get("p95") is None:
        return False
    if now["p95"] > limit:
        return True
    return was.get("p50") is not None and now["p50"] > max(1.5 * was["p50"], was["p50"] + 500)


class HealthCheck:
    """Writes the report once a day and keeps the last ones."""

    def __init__(self, ctx: "AppContext") -> None:
        self.ctx = ctx
        self._db_lock = RLock()
        self._running = asyncio.Lock()
        with self._db_lock:
            ctx.db.executescript(_SCHEMA)
            ctx.db.commit()

    @property
    def mode(self) -> str:
        value = get_setting(self.ctx.db, "health_mode")
        return value if value in MODES else FIGURES

    def configure(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("mode")
        set_setting(self.ctx.db, "health_mode", mode)

    def reports(self, limit: int = 14) -> List[Dict[str, Any]]:
        """Newest first."""
        with self._db_lock:
            rows = self.ctx.db.execute(
                "SELECT id, created_at, report FROM health_reports ORDER BY id DESC LIMIT ?",
                (limit,)).fetchall()
        return [{"id": r["id"], "at": r["created_at"], **json.loads(r["report"])} for r in rows]

    def status(self) -> Dict[str, Any]:
        return {"mode": self.mode, "running": self._running.locked(), "reports": self.reports()}

    def due(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        if self.mode == OFF or time.localtime(now).tm_hour < FROM_HOUR:
            return False
        last = self.reports(1)
        return not last or time.localtime(last[0]["at"])[:3] != time.localtime(now)[:3]

    # --- Gathering -----------------------------------------------------------------

    def _commands(self, since: float) -> List[Dict[str, Any]]:
        with self._db_lock:
            return [dict(r) for r in self.ctx.db.execute(
                "SELECT created_at, satellite_id, outcome, transcript_timing "
                "FROM recognition_events WHERE created_at >= ?", (since,))]

    def _wake_words(self, since: float) -> List[Dict[str, Any]]:
        proxy = getattr(self.ctx, "wake_proxy", None)
        found = []
        for row in proxy.history() if proxy is not None else []:
            try:
                at = datetime.fromisoformat(row.get("at") or "").timestamp()
            except ValueError:
                continue
            if at >= since:
                found.append({**row, "created_at": at})
        return found

    def measure(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Today's figures, those from before, and what stands out."""
        now = time.time() if now is None else now
        today, start = now - DAY, now - DAY * (1 + USUAL_DAYS)
        commands, wakes = self._commands(start), self._wake_words(start)

        def part(rows, recent: bool):
            return [r for r in rows if (r["created_at"] >= today) == recent]

        figures = {
            name: {**summarise_commands(part(commands, recent)),
                   "wake_words": summarise_wake_words(part(wakes, recent))}
            for name, recent in (("today", True), ("before", False))}
        # A new installation has no seven days yet.
        oldest = min((r["created_at"] for r in commands + wakes), default=today)
        days = max(1.0, (today - oldest) / DAY) if oldest < today else 0
        findings = find(figures["today"], figures["before"], days)
        findings += self._own_troubles(today)
        for f in findings:
            if "satellite" in f:
                f["satellite"] = self.ctx.satellite_label(f["satellite"])
        for name in figures:
            figures[name]["satellites"] = {
                self.ctx.satellite_label(sat): n
                for sat, n in figures[name]["satellites"].items() if sat}
        return {**figures, "findings": findings}

    def _own_troubles(self, since: float) -> List[Dict[str, Any]]:
        last = self.ctx.learner.status()["last"]
        if last and last.get("error") and last["at"] >= since:
            return [{"key": "learning_failed", "level": WARN, "error": last["error"]}]
        return []

    # --- The report --------------------------------------------------------------------

    async def run_once(self) -> Dict[str, Any]:
        async with self._running:
            report = await asyncio.to_thread(self.measure)
            if self.mode == WORDS and report["today"]["commands"]:
                report.update(await self._in_words(report))
            with self._db_lock:
                self.ctx.db.execute("INSERT INTO health_reports(created_at, report) VALUES(?, ?)",
                                    (time.time(), json.dumps(report, ensure_ascii=False)))
                self.ctx.db.execute(
                    "DELETE FROM health_reports WHERE id <= "
                    "(SELECT MAX(id) FROM health_reports) - ?", (KEEP_REPORTS,))
                self.ctx.db.commit()
            self._tell(report)
            _LOGGER.info("Health check: %s",
                         ", ".join(f["key"] for f in report["findings"]) or "nothing stands out")
            return self.reports(1)[0]

    async def _in_words(self, report: Dict[str, Any]) -> Dict[str, str]:
        data = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        try:
            answer = await self.ctx.ai.ask(
                "Gesundheitscheck", _INSTRUCTIONS.format(data=data),
                ai_task=self.ctx.memory.ai_task)
        except RuntimeError as exc:
            # The figures are worth having without the words.
            return {"summary_error": str(exc)[:200]}
        return {"summary": several_lines(answer, MAX_SUMMARY)}

    def _tell(self, report: Dict[str, Any]) -> None:
        """A note to the maintainer when something needs looking at. Only the
        latest one stays: yesterday's says nothing about today."""
        board = self.ctx.board
        if not board.enabled:
            return
        for message in board.messages(recipient=MAINTAINER, open_only=True):
            if message["sender"] == MURDOCK and message["text"].startswith(_MESSAGE):
                board.delete(message["id"])
        serious = dict.fromkeys(_NAMES[f["key"]] for f in report["findings"] if f["level"] == WARN)
        if not serious:
            return
        words = report.get("summary") or "Einzelheiten stehen unter Mehr → Gesundheitscheck."
        try:
            board.post(MURDOCK, MAINTAINER, one_line(f"{_MESSAGE}{', '.join(serious)}. {words}", 400))
        except ValueError as exc:
            _LOGGER.debug("The health check left no message: %r", exc)

    async def run(self) -> None:
        while True:
            await asyncio.sleep(CHECK_EVERY_SECONDS)
            try:
                self.ctx.board.tidy()
                if self.due():
                    await self.run_once()
            except Exception:
                _LOGGER.exception("The health check failed")
