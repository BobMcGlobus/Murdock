"""Which recorded wake words a person should judge, and what to show them.

Only labelled runs tell false alarms from wake words that were missed, and
nobody labels hundreds of them. So a review asks about the runs Murdock was
unsure of, and leaves the clear ones alone.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime
from typing import Callable, Container, Iterable, Optional

#: Nothing judged it: let through unchecked, or only collected.
UNCHECKED = "unchecked"
#: Refused, though a model came close and the voice is near a known one.
VOICE = "voice"
#: Refused, but it had gone ahead already.
WENT_AHEAD = "went_ahead"
#: Its checks did not agree.
DISAGREE = "disagree"
#: A score so near its threshold that it could have gone the other way.
CLOSE = "close"
#: Refused by one check alone, which did not say how sure it was.
REFUSED = "refused"
#: Accepted, and then nobody said anything.
SILENT = "silent"

#: How near is near, as a share of the threshold.
_CLOSE_SHARE = 0.1

#: A command is in the log this long after its wake word at the latest: the
#: longest run, and time to transcribe it.
_COMMAND_SECONDS = 60


def _judged(row: dict) -> list[dict]:
    """The checks that came to a verdict; one that was skipped, failed or
    ran out of time did not."""
    # Rows from before the cascades have a verdict per verifier instead.
    stages = row.get("stages") or [{"verdict": row.get(source)} for source in ("en", "de")]
    return [s for s in stages if s.get("verdict") in ("accepted", "rejected")]


def _is_close(stage: dict) -> bool:
    score, threshold = stage.get("score"), stage.get("threshold")
    return score is not None and threshold is not None \
        and abs(score - threshold) <= _CLOSE_SHARE * abs(threshold)


def doubt(row: dict) -> Optional[str]:
    """Why a person should judge this run. None if it was clear, has a
    label already, or was no wake word in earnest."""
    if row.get("label") or row.get("training") or not row.get("wake_word"):
        return None
    judged = _judged(row)
    if not judged:
        return UNCHECKED
    if row.get("would_refuse"):
        return WENT_AHEAD
    if row.get("voice_would_accept"):
        return VOICE
    if len({s["verdict"] for s in judged}) > 1:
        return DISAGREE
    if any(_is_close(s) for s in judged):
        return CLOSE
    if judged[0]["verdict"] == "rejected":
        alone = len(judged) == 1 and judged[0].get("score") is None
        return REFUSED if alone else None
    return SILENT if row.get("endpoint") == "no_speech" else None


def open_runs(rows: Iterable[dict], clips: Container[str]) -> list[dict]:
    """The runs waiting for a judgement whose recording is still there."""
    return [row for row in rows if row.get("clip") in clips and doubt(row)]


def _seconds(row: dict) -> float:
    return datetime.fromisoformat(row["at"]).timestamp()


def _commands(rows: Iterable[dict], events: Iterable[dict]) -> dict[Optional[str], dict]:
    """What was said in each run, by its recording. The log does not say which
    run a command came from: it is taken to be the last one on the same
    satellite before it, with a wake word or without. A run whose wake word
    came separately stands for that recording."""
    runs: dict[Optional[str], list[tuple[float, Optional[str]]]] = {}
    for row in rows:
        runs.setdefault(row.get("satellite_id"), []).append(
            (_seconds(row), row.get("clip") or row.get("heard_clip")))
    for known in runs.values():
        known.sort(key=lambda run: run[0])
    out: dict[Optional[str], dict] = {}
    for event in events:
        before = runs.get(event["satellite_id"], [])
        i = bisect_right(before, event["created_at"], key=lambda run: run[0]) - 1
        if i >= 0 and event["created_at"] - before[i][0] <= _COMMAND_SECONDS:
            out.setdefault(before[i][1], event)
    return out


def to_judge(rows: list[dict], clips: Container[str], limit: int,
             events_since: Callable[[float], list[dict]]) -> list[dict]:
    """The newest open runs, newest first, each with what a person needs to
    judge it: where and when, what Murdock did and why it was unsure, and the
    command that followed, if any.

    ``events_since`` gives the log's entries from a time on, oldest first.
    """
    newest = open_runs(rows, clips)[:-limit - 1:-1]
    if not newest:
        return []
    commands = _commands((r for r in rows if r["at"] >= newest[-1]["at"]),
                         events_since(_seconds(newest[-1])))
    out = []
    for row in newest:
        accepted = row.get("verdict") != "rejected"
        out.append({
            "clip": row["clip"],
            "created_at": _seconds(row),
            "satellite_id": row.get("satellite_id"),
            "wake_word": row["wake_word"],
            "wake_word_ms": row.get("wake_word_audio_ms"),
            "accepted": accepted,
            "doubt": doubt(row),
            "voice": (row.get("voice_would_accept") or {}).get("speaker"),
            # A refused wake word is not followed by a command of its own.
            "command": commands.get(row["clip"]) if accepted else None,
        })
    return out


__all__ = ["CLOSE", "DISAGREE", "REFUSED", "SILENT", "UNCHECKED", "VOICE", "doubt",
           "open_runs", "to_judge"]
