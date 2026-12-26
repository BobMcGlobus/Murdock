"""Which wake words a person is asked to judge.

Without judgements there is no telling how often a wake word goes off by
mistake, and nothing to improve a model with. Nobody judges hundreds of
runs, so the review asks about the ones Murdock was unsure of.
"""

from __future__ import annotations

import json
from datetime import datetime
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
    VOICE,
    doubt,
    to_judge,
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
    (_run(_stage("rejected", score=6.5, threshold=8.0),
          voice_would_accept={"speaker": "Mia"}), VOICE),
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
    context.setdefault("quiet", SimpleNamespace(touch=lambda: None))
    app.state.context = SimpleNamespace(**context)
    app.include_router(wake_router)
    app.include_router(recognition_router)
    return TestClient(app)


def _seconds(at: str) -> float:
    return datetime.fromisoformat(at).timestamp()


def _event(at: str, satellite="assist_satellite.kitchen", text="Lights off"):
    return {"id": 1, "created_at": _seconds(at), "satellite_id": satellite,
            "outcome": "match", "matched_speaker": "Mia", "transcript": text}


def test_a_run_comes_with_the_command_that_followed_it():
    """Often enough to tell a wake word that was meant without listening."""
    kitchen, hall = "assist_satellite.kitchen", "assist_satellite.hall"
    rows = [
        _run(at="2026-12-20T18:00:00", clip="1", satellite_id=kitchen),
        _run(at="2026-12-20T18:00:02", clip="2", satellite_id=hall),
        # Home Assistant asked back: a run of its own, without a wake word.
        _run(at="2026-12-20T18:00:12", clip=None, satellite_id=hall, wake_word=None),
        _run(at="2026-12-20T18:00:30", clip="3", satellite_id=kitchen),
        _run(_stage("rejected"), at="2026-12-20T18:05:00", clip="4", satellite_id=kitchen,
             verdict="rejected"),
        _run(at="2026-12-20T18:10:00", clip="5", satellite_id=kitchen),
    ]
    events = [_event("2026-12-20T18:00:05", text="Lights off"),
              _event("2026-12-20T18:00:16", hall, text="The answer"),
              _event("2026-12-20T18:00:35", text="Lights on"),
              _event("2026-12-20T18:00:50", text="And the radio"),
              _event("2026-12-20T18:05:04", text="By the button"),
              _event("2026-12-20T18:12:00", text="Much later")]
    asked = []
    runs = to_judge(rows, {"1", "2", "3", "4", "5"}, 300,
                    lambda since: asked.append(since) or events)
    assert [r["clip"] for r in runs] == ["5", "4", "3", "2", "1"]
    said = {r["clip"]: r["command"] and r["command"]["transcript"] for r in runs}
    assert said == {"1": "Lights off", "2": None, "3": "Lights on", "4": None, "5": None}
    assert asked == [_seconds("2026-12-20T18:00:00")]
    assert [r["accepted"] for r in runs] == [True, False, True, True, True]


def _review_api(tmp_path, rows, wavs):
    proxy = _proxy(tmp_path)
    proxy.runs_dir.mkdir(parents=True, exist_ok=True)
    for name in wavs:
        (proxy.runs_dir / name).write_bytes(b"RIFF " + name.encode())
    (proxy.runs_dir / "runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    log = RecognitionLog(open_db(tmp_path / "m.db"))
    return proxy, _api(wake_proxy=proxy, recognition=log,
                       satellite_label=lambda sid: {"assist_satellite.x": "Kitchen"}.get(sid, sid))


def test_the_api_lists_what_can_still_be_listened_to(tmp_path):
    rows = [
        _run(clip="a.wav", at="2026-12-20T18:00:00", satellite_id="assist_satellite.x"),
        _run(CLEAR, clip="b.wav"),
        _run(CLEAR, _stage("rejected"), clip="c.wav", at="2026-12-20T19:00:00"),
        _run(clip="long-gone.wav"),
        _run(clip=None),
    ]
    _, api = _review_api(tmp_path, rows, ("a.wav", "b.wav", "c.wav"))
    with api as client:
        assert client.get("/api/wake/review").json() == {"open": 2}
        listed = client.get("/api/wake/review", params={"limit": 300}).json()
        assert [(r["clip"], r["doubt"]) for r in listed["runs"]] == [
            ("c.wav", DISAGREE), ("a.wav", UNCHECKED)]
        assert listed["runs"][1]["satellite_name"] == "Kitchen"
        newest = client.get("/api/wake/review", params={"limit": 1}).json()
        assert newest["open"] == 2 and [r["clip"] for r in newest["runs"]] == ["c.wav"]


def test_the_api_plays_wake_words_and_nothing_else(tmp_path):
    (tmp_path / "secret.wav").write_bytes(b"secret")
    proxy, api = _review_api(tmp_path, [_run(clip="a.wav")], ("a.wav",))
    with api as client:
        clip = client.get("/api/wake/review/a.wav/audio")
        assert clip.content == b"RIFF a.wav" and clip.headers["content-type"] == "audio/wav"
        for name in ("b.wav", "runs.jsonl", "..%2Fsecret.wav", "..%5Csecret.wav", "%2e%2e"):
            assert client.get(f"/api/wake/review/{name}/audio").status_code == 404, name


def test_judging_marks_one_run_and_can_be_taken_back(tmp_path):
    """Two satellites heard it in the same second: only one is judged."""
    rows = [_run(clip="near.wav"), _run(clip="far.wav")]
    proxy, api = _review_api(tmp_path, rows, ("near.wav", "far.wav"))
    labels = lambda: {r["clip"]: r["label"] for r in proxy.history()}
    with api as client:
        judge = lambda clip, label: client.put(f"/api/wake/review/{clip}", json={"label": label})
        assert judge("near.wav", "wake").json() == {"open": 1}
        assert labels() == {"near.wav": "wake", "far.wav": None}
        assert judge("far.wav", "false").json() == {"open": 0}
        assert judge("near.wav", None).json() == {"open": 1}
        assert labels() == {"near.wav": None, "far.wav": "false"}
        assert judge("gone.wav", "wake").status_code == 404
        assert judge("near.wav", "maybe").status_code == 422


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
