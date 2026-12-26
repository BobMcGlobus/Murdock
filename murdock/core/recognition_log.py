"""Audit log of every Wyoming session decision.

One row per completed utterance: who was recognised (or not), how long
the audio was, which gate path the session took, and the final
transcript that was handed back to the satellite. Kept short by a
rolling cap so the table never becomes a liability.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from threading import RLock
from typing import List, Optional

_LOGGER = logging.getLogger("murdock.recognition_log")

# Upper bound on rows kept in the table. Anything older than this is
# trimmed on insert so the audit log stays cheap to query and the DB
# file doesn't grow unbounded on a busy satellite.
_MAX_ROWS_DEFAULT = 2000


# Canonical outcome labels used across the handler + UI.
OUTCOME_MATCH = "match"
OUTCOME_UNKNOWN_FORWARDED = "unknown-forwarded"
# Margin gate: best speaker matched the absolute threshold, but the
# second-best speaker was too close behind to trust the identity.
OUTCOME_UNCERTAIN_FORWARDED = "uncertain-forwarded"
OUTCOME_BLOCKED_UNCERTAIN = "blocked-uncertain"
OUTCOME_BLOCKED_NO_MATCH = "blocked-no-match"
OUTCOME_BLOCKED_NO_SPEAKERS = "blocked-no-speakers"
OUTCOME_BLOCKED_EMBED_FAILED = "blocked-embed-failed"
OUTCOME_PASSTHROUGH_SHORT = "passthrough-short"
OUTCOME_PASSTHROUGH_NO_SPEAKERS = "passthrough-no-speakers"
OUTCOME_BLOCKED_TV_NOISE = "blocked-tv-noise"
OUTCOME_BLOCKED_EARLY_REJECT = "blocked-early-reject"
OUTCOME_EMPTY = "empty"
# The speaker said the wake word was a mistake.
OUTCOME_CANCELLED = "cancelled"
# The wake word fired and nobody said anything.
OUTCOME_NO_SPEECH = "no-speech"
# The checks refused the wake word, but the satellite had started already.
OUTCOME_FALSE_WAKE = "false-wake"
# A wake word training's recording: nothing transcribed, nothing answered.
OUTCOME_TRAINING = "training"


@dataclass
class RecognitionEvent:
    id: int
    created_at: float
    session_id: str
    satellite_id: Optional[str]
    duration_sec: float
    outcome: str
    matched_speaker: Optional[str]
    distance: Optional[float]
    threshold: Optional[float]
    verify_ms: Optional[float]
    transcript: Optional[str]
    # A/B shadow: a second STT engine's transcript of the same audio,
    # filled in asynchronously after the event was recorded.
    shadow_transcript: Optional[str] = None
    shadow_engine: Optional[str] = None
    # Speaker weight (plan §11) and best-vs-second-best margin used by
    # the margin gate — logged so "why didn't the rule fire" stays
    # answerable later.
    weight: Optional[float] = None
    margin: Optional[float] = None
    # Wall-clock time each STT engine needed for this utterance, so the
    # A/B comparison covers speed and not just wording.
    transcript_ms: Optional[float] = None
    shadow_ms: Optional[float] = None
    # Breakdown of the primary engine's request: TTFB vs body download,
    # plus what was actually uploaded. One number can't distinguish
    # "the model thought hard" from "the upload crawled".
    transcript_timing: Optional[dict] = None
    # Which recordings of this utterance are still stored: "mic",
    # "upload", or neither once they have aged out.
    audio: List[str] = field(default_factory=list)
    # Every shadow service's reading of this utterance. Events logged
    # before multiple shadows existed carry their single legacy shadow
    # here too, so the UI has one shape to render.
    shadows: List[dict] = field(default_factory=list)
    # Whether the utterance was whispered, and how strongly — the score
    # is what makes the threshold tunable against real recordings.
    whisper: bool = False
    whisper_score: Optional[float] = None
    # Every enrolled voice heard in the clip, JSON-decoded.
    speakers: List[dict] = field(default_factory=list)


def _decode_timing(raw) -> Optional[dict]:
    """Decode the stored request breakdown, tolerating anything malformed."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _decode_speakers(raw) -> List[dict]:
    """Decode the stored roster, tolerating anything malformed."""
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return data if isinstance(data, list) else []


class RecognitionLog:
    """Thread-safe store for recognition events.

    Writes are cheap (single INSERT + opportunistic trim) and do NOT
    block on heavy queries; the handler can call :meth:`record` from a
    background thread via ``asyncio.to_thread``.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        max_rows: int = _MAX_ROWS_DEFAULT,
    ) -> None:
        self.conn = conn
        self.max_rows = max_rows
        self._lock = RLock()

    def record(
        self,
        *,
        session_id: str,
        satellite_id: Optional[str],
        duration_sec: float,
        outcome: str,
        matched_speaker: Optional[str] = None,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        verify_ms: Optional[float] = None,
        transcript: Optional[str] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
        transcript_ms: Optional[float] = None,
        transcript_timing: Optional[dict] = None,
        whisper: bool = False,
        whisper_score: Optional[float] = None,
        speakers: Optional[List[dict]] = None,
    ) -> int:
        """Insert one event row and return its id."""
        now = time.time()
        # Clamp transcript length so a runaway STT output never bloats
        # the audit table. 1 kB is plenty for voice commands.
        safe_transcript = None
        if transcript:
            safe_transcript = transcript[:1024]
        with self._lock:
            try:
                cur = self.conn.execute(
                    "INSERT INTO recognition_events("
                    "created_at, session_id, satellite_id, duration_sec, "
                    "outcome, matched_speaker, distance, threshold, "
                    "verify_ms, transcript, "
                    "weight, margin, transcript_ms, whisper, "
                    "whisper_score, speakers, transcript_timing) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        now,
                        session_id,
                        satellite_id,
                        duration_sec,
                        outcome,
                        matched_speaker,
                        distance,
                        threshold,
                        verify_ms,
                        safe_transcript,
                        weight,
                        margin,
                        transcript_ms,
                        1 if whisper else 0,
                        whisper_score,
                        json.dumps(speakers) if speakers else None,
                        json.dumps(transcript_timing) if transcript_timing else None,
                    ),
                )
                row_id = int(cur.lastrowid)
                self._trim_locked()
                self.conn.commit()
                _LOGGER.info(
                    "Recorded event #%d [%s] outcome=%s speaker=%s "
                    "duration=%.2fs transcript=%r",
                    row_id, session_id, outcome, matched_speaker or "-",
                    duration_sec, (safe_transcript or "")[:60],
                )
                return row_id
            except Exception:
                _LOGGER.exception("Failed to record recognition event")
                return 0

    def _trim_locked(self) -> None:
        """Keep only the latest ``max_rows`` entries. Caller holds the lock."""
        if self.max_rows <= 0:
            return
        self.conn.execute(
            "DELETE FROM recognition_events WHERE id IN ("
            "SELECT id FROM recognition_events "
            "ORDER BY created_at DESC LIMIT -1 OFFSET ?"
            ")",
            (self.max_rows,),
        )
        self.conn.execute(
            "DELETE FROM shadow_results WHERE event_id NOT IN "
            "(SELECT id FROM recognition_events)"
        )
        self.conn.execute(
            "DELETE FROM event_audio WHERE event_id NOT IN "
            "(SELECT id FROM recognition_events)"
        )

    def list_events(
        self,
        *,
        limit: int = 100,
        outcome: Optional[str] = None,
        speaker: Optional[str] = None,
    ) -> List[RecognitionEvent]:
        """The newest events. ``outcome`` may name several, comma-separated."""
        clauses: List[str] = []
        params: List = []
        if outcome:
            wanted = outcome.split(",")
            clauses.append(f"outcome IN ({', '.join('?' * len(wanted))})")
            params.extend(wanted)
        if speaker:
            clauses.append("matched_speaker = ?")
            params.append(speaker)
        where = ""
        if clauses:
            where = "WHERE " + " AND ".join(clauses)
        params.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, created_at, session_id, satellite_id, duration_sec, "
                "outcome, matched_speaker, distance, threshold, verify_ms, "
                "transcript, shadow_transcript, shadow_engine, weight, margin, "
                "transcript_ms, shadow_ms, whisper, whisper_score, speakers, "
                "transcript_timing "
                f"FROM recognition_events {where} "
                "ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        events = [
            RecognitionEvent(
                id=row["id"],
                created_at=row["created_at"],
                session_id=row["session_id"],
                satellite_id=row["satellite_id"],
                duration_sec=row["duration_sec"],
                outcome=row["outcome"],
                matched_speaker=row["matched_speaker"],
                distance=row["distance"],
                threshold=row["threshold"],
                verify_ms=row["verify_ms"],
                transcript=row["transcript"],
                shadow_transcript=row["shadow_transcript"] if "shadow_transcript" in row.keys() else None,
                shadow_engine=row["shadow_engine"] if "shadow_engine" in row.keys() else None,
                weight=row["weight"] if "weight" in row.keys() else None,
                margin=row["margin"] if "margin" in row.keys() else None,
                transcript_ms=row["transcript_ms"] if "transcript_ms" in row.keys() else None,
                shadow_ms=row["shadow_ms"] if "shadow_ms" in row.keys() else None,
                transcript_timing=_decode_timing(
                    row["transcript_timing"]
                    if "transcript_timing" in row.keys() else None
                ),
                whisper=bool(row["whisper"]) if "whisper" in row.keys() and row["whisper"] else False,
                whisper_score=row["whisper_score"] if "whisper_score" in row.keys() else None,
                speakers=_decode_speakers(row["speakers"] if "speakers" in row.keys() else None),
            )
            for row in rows
        ]
        by_audio = self.audio_for([e.id for e in events])
        for event in events:
            event.audio = by_audio.get(event.id, [])
        by_event = self.shadows_for([e.id for e in events])
        for event in events:
            found = by_event.get(event.id)
            if found:
                event.shadows = found
            elif event.shadow_engine:
                # Logged before multiple shadows existed: present the one
                # legacy shadow in the same shape as the new ones.
                event.shadows = [{
                    "service_id": None,
                    "engine": event.shadow_engine,
                    "transcript": event.shadow_transcript or "",
                    "ms": event.shadow_ms,
                    "error": None,
                }]
        return events

    def engine_stats(self, *, since_seconds: float = 7 * 24 * 3600) -> dict:
        """Latency and failure rate per STT engine, from real utterances.

        Two sources: what each main answered (its time is in the event's
        timing — or, when a fallback overtook it, in the late result
        logged with the shadows) and every shadow's reading. Picking an
        engine on these numbers beats picking it on a benchmark page.
        """
        cutoff = time.time() - since_seconds
        samples: dict = {}

        def add(name, ms, failed):
            if not name:
                return
            entry = samples.setdefault(name, {"ms": [], "errors": 0, "n": 0})
            entry["n"] += 1
            if failed:
                entry["errors"] += 1
            elif ms is not None:
                entry["ms"].append(float(ms))

        with self._lock:
            events = self.conn.execute(
                "SELECT transcript_timing FROM recognition_events "
                "WHERE created_at > ? AND transcript_timing IS NOT NULL",
                (cutoff,),
            ).fetchall()
            shadows = self.conn.execute(
                "SELECT engine, ms, error FROM shadow_results WHERE created_at > ?",
                (cutoff,),
            ).fetchall()
        for row in events:
            try:
                timing = json.loads(row["transcript_timing"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(timing, dict) or timing.get("overtaken"):
                continue  # counted from its late result instead
            add(timing.get("main_engine"), timing.get("main_ms"), timing.get("main_error"))
        for row in shadows:
            add(row["engine"], row["ms"], bool(row["error"]))

        def pct(values, q):
            if not values:
                return None
            ordered = sorted(values)
            k = (len(ordered) - 1) * q
            lo = int(k)
            hi = min(lo + 1, len(ordered) - 1)
            return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 1)

        return {
            name: {
                "n": e["n"],
                "errors": e["errors"],
                "p50_ms": pct(e["ms"], 0.5),
                "p95_ms": pct(e["ms"], 0.95),
            }
            for name, e in samples.items()
        }

    def commands_since(self, since: float) -> List[dict]:
        """Every event from then on, oldest first, with just enough to find
        the command that belongs to something else."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, created_at, satellite_id, outcome, matched_speaker, transcript "
                "FROM recognition_events WHERE created_at >= ? ORDER BY created_at",
                (float(since),),
            ).fetchall()
        return [dict(row) for row in rows]

    def store_audio(
        self, event_id: int, kind: str, pcm: bytes, *, sample_rate: int = 16000,
        keep_events: int = 20,
    ) -> bool:
        """Keep this event's audio, dropping all but the newest events'.

        Storage is bounded by event count rather than age: it is a
        debugging aid, and what you want is always the last handful of
        utterances, whenever they happened.
        """
        if not event_id or not pcm or keep_events <= 0:
            return False
        with self._lock:
            try:
                self.conn.execute(
                    "INSERT OR REPLACE INTO event_audio "
                    "(event_id, kind, audio, sample_rate, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (int(event_id), kind, sqlite3.Binary(pcm), int(sample_rate), time.time()),
                )
                # A row is one recording, and an event has up to three.
                # Without DISTINCT the limit would count those.
                self.conn.execute(
                    "DELETE FROM event_audio WHERE event_id NOT IN ("
                    "SELECT DISTINCT event_id FROM event_audio "
                    "ORDER BY event_id DESC LIMIT ?)",
                    (int(keep_events),),
                )
                self.conn.commit()
                return True
            except Exception:
                _LOGGER.exception("Failed to store event audio")
                return False

    def get_audio(self, event_id: int, kind: str) -> Optional[tuple]:
        """``(pcm, sample_rate)`` for one stored clip, or None."""
        with self._lock:
            row = self.conn.execute(
                "SELECT audio, sample_rate FROM event_audio "
                "WHERE event_id = ? AND kind = ?", (int(event_id), kind),
            ).fetchone()
        if not row:
            return None
        return bytes(row["audio"]), int(row["sample_rate"])

    def audio_for(self, event_ids: List[int]) -> dict:
        """``{event_id: [kind, ...]}`` so the log can offer what exists."""
        ids = [int(i) for i in event_ids if i]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        with self._lock:
            rows = self.conn.execute(
                "SELECT event_id, kind FROM event_audio "
                f"WHERE event_id IN ({placeholders}) ORDER BY kind", ids,
            ).fetchall()
        out: dict = {}
        for row in rows:
            out.setdefault(int(row["event_id"]), []).append(row["kind"])
        return out

    def add_shadow_result(
        self,
        event_id: int,
        *,
        service_id: Optional[int],
        engine: str,
        transcript: str,
        ms: Optional[float],
        error: Optional[str] = None,
    ) -> bool:
        """Store one shadow service's reading of an already-logged event.

        Returns False when the event has already been trimmed away.
        """
        if not event_id:
            return False
        with self._lock:
            try:
                exists = self.conn.execute(
                    "SELECT 1 FROM recognition_events WHERE id = ?", (int(event_id),)
                ).fetchone()
                if not exists:
                    return False
                self.conn.execute(
                    "INSERT INTO shadow_results (event_id, service_id, engine, "
                    "transcript, ms, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        int(event_id), service_id, engine,
                        (transcript or "")[:1024], ms, error, time.time(),
                    ),
                )
                self.conn.commit()
                return True
            except Exception:
                _LOGGER.exception("Failed to store shadow result")
                return False

    def shadows_for(self, event_ids: List[int]) -> dict:
        """``{event_id: [shadow, ...]}`` for a page of events, in one query."""
        ids = [int(i) for i in event_ids if i]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        with self._lock:
            rows = self.conn.execute(
                "SELECT event_id, service_id, engine, transcript, ms, error "
                f"FROM shadow_results WHERE event_id IN ({placeholders}) "
                "ORDER BY id",
                ids,
            ).fetchall()
        out: dict = {}
        for row in rows:
            out.setdefault(int(row["event_id"]), []).append({
                "service_id": row["service_id"],
                "engine": row["engine"],
                "transcript": row["transcript"] or "",
                "ms": row["ms"],
                "error": row["error"],
            })
        return out

    def stats(self, *, since_seconds: float = 24 * 3600) -> dict:
        """Return counts per outcome and per speaker for the last window."""
        cutoff = time.time() - since_seconds
        with self._lock:
            per_outcome = self.conn.execute(
                "SELECT outcome, COUNT(*) AS n FROM recognition_events "
                "WHERE created_at >= ? GROUP BY outcome",
                (cutoff,),
            ).fetchall()
            per_speaker = self.conn.execute(
                "SELECT matched_speaker AS speaker, COUNT(*) AS n "
                "FROM recognition_events "
                "WHERE created_at >= ? AND matched_speaker IS NOT NULL "
                "GROUP BY matched_speaker ORDER BY n DESC",
                (cutoff,),
            ).fetchall()
        return {
            "window_seconds": since_seconds,
            "per_outcome": {row["outcome"]: row["n"] for row in per_outcome},
            "per_speaker": {row["speaker"]: row["n"] for row in per_speaker},
        }

    def clear(self) -> int:
        with self._lock:
            cur = self.conn.execute("DELETE FROM recognition_events")
            self.conn.execute("DELETE FROM shadow_results")
            self.conn.execute("DELETE FROM event_audio")
            self.conn.commit()
            return cur.rowcount
