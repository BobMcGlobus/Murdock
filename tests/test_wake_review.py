"""Which wake words a person is asked to judge.

Without judgements there is no telling how often a wake word goes off by
mistake, and nothing to improve a model with. Nobody judges hundreds of
runs, so the review asks about the ones Murdock was unsure of.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from murdock.api.routes_recognition import router as recognition_router
from murdock.api.routes_wake import router as wake_router
from murdock.core.db import open_db
from murdock.core.recognition_log import RecognitionLog
from murdock.core.wake_review import (
    CLOSE,
    DISAGREE,
    REFUSED,
    SILENT,
    UNCHECKED,
    doubt,
)
from test_wake_proxy import _proxy


def _stage(verdict="accepted", score=None, threshold=None):
    return {"id": "x", "kind": "model" if score else "remote", "role": "required",
            "verdict": verdict, "score": score, "threshold": threshold}


def _run(*stages, **fields):
    return {"at": "2026-12-20T18:00:00", "wake_word": "Satori", "clip": "a.wav",
            "stages": list(stages), "endpoint": "silence", "label": None, **fields}


CLEAR = _stage(score=11.0, threshold=8.0)


@pytest.mark.parametrize("run, reason", [
    # Clear: nobody needs to be asked.
    (_run(CLEAR), None),
    (_run(CLEAR, _stage()), None),
    (_run(_stage("rejected", score=3.0, threshold=8.0)), None),
    (_run(_stage("rejected"), _stage("rejected")), None),
    # A check that did not get to a verdict neither agrees nor disagrees.
    (_run(CLEAR, _stage("timeout")), None),
    # Unsure, and why.
    (_run(), UNCHECKED),
    (_run(_stage("skipped"), _stage("error")), UNCHECKED),
    (_run(CLEAR, _stage("rejected")), DISAGREE),
    (_run(_stage(score=8.6, threshold=8.0)), CLOSE),
    (_run(_stage("rejected", score=0.46, threshold=0.5)), CLOSE),
    (_run(_stage("rejected")), REFUSED),
    (_run(CLEAR, endpoint="no_speech"), SILENT),
    # Judged already, recorded in a training, or no wake word at all.
    (_run(label="false"), None),
    (_run(training="t1"), None),
    (_run(wake_word=None), None),
])
def test_the_review_asks_about_unsure_runs_only(run, reason):
    assert doubt(run) == reason


def test_runs_from_before_the_cascades_count_too():
    """They have a verdict per verifier, and no stages."""
    old = {"at": "2026-11-30T18:00:00", "wake_word": "okay nabu", "clip": "a.wav"}
    assert doubt({**old, "en": "accepted", "de": "rejected"}) == DISAGREE
    assert doubt({**old, "en": "accepted", "de": "accepted"}) is None
    assert doubt({**old, "en": "accepted", "de": None}) is None


def _api(**context):
    app = FastAPI()
    app.state.context = SimpleNamespace(**context)
    app.include_router(wake_router)
    app.include_router(recognition_router)
    return TestClient(app)


def test_the_api_counts_what_can_still_be_listened_to(tmp_path):
    proxy = _proxy(tmp_path)
    proxy.runs_dir.mkdir(parents=True, exist_ok=True)
    for name in ("a.wav", "b.wav", "c.wav"):
        (proxy.runs_dir / name).write_bytes(b"RIFF")
    rows = [
        _run(clip="a.wav"),
        _run(CLEAR, clip="b.wav"),
        _run(CLEAR, _stage("rejected"), clip="c.wav"),
        _run(clip="long-gone.wav"),
        _run(clip=None),
    ]
    (proxy.runs_dir / "runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with _api(wake_proxy=proxy) as client:
        assert client.get("/api/wake/review").json() == {"open": 2}


def test_without_the_proxy_there_is_nothing_to_review():
    with _api(wake_proxy=None) as client:
        assert client.get("/api/wake/review").status_code == 404


def test_the_log_filters_by_several_outcomes(tmp_path):
    """The history has one filter for everything that was blocked."""
    log = RecognitionLog(open_db(tmp_path / "m.db"))
    for outcome in ("match", "blocked-tv-noise", "blocked-no-match", "empty"):
        log.record(session_id=outcome, satellite_id=None, duration_sec=1.0, outcome=outcome)
    unknown = SimpleNamespace(map_sessions_to_samples=lambda sessions: {})
    with _api(recognition=log, unknown=unknown, satellite_label=lambda sid: "") as client:
        def outcomes(wanted):
            events = client.get("/api/recognition", params={"outcome": wanted}).json()["events"]
            return {e["outcome"] for e in events}
        assert outcomes("blocked-tv-noise,blocked-no-match") == {
            "blocked-tv-noise", "blocked-no-match"}
        assert outcomes("match") == {"match"}
