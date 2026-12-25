"""Which recorded wake words a person should judge.

Only labelled runs tell false alarms from wake words that were missed, and
nobody labels hundreds of them. So a review asks about the runs Murdock was
unsure of, and leaves the clear ones alone.
"""

from __future__ import annotations

from typing import Container, Iterable, Optional

#: Nothing judged it: let through unchecked, or only collected.
UNCHECKED = "unchecked"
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


__all__ = ["CLOSE", "DISAGREE", "REFUSED", "SILENT", "UNCHECKED", "doubt", "open_runs"]
