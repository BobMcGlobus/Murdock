"""A voice a little over the threshold counts when it leads clearly."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_transcript_audio import JONAS, _pcm, _run, _setup, _tone

from murdock.api.routes_settings import (
    SettingsPatch,
    patch_settings,
    threshold_recommendation,
)
from murdock.core.db import open_db
from murdock.core.speaker_store import SpeakerStore, _embedding_to_blob

THRESHOLD = 0.35
VOICE = np.eye(192, dtype=np.float32)[0]


def _at(distance: float, axis: int) -> np.ndarray:
    """A voiceprint this far from VOICE."""
    v = np.zeros(192, dtype=np.float32)
    v[0], v[axis] = 1 - distance, np.sqrt(1 - (1 - distance) ** 2)
    return v


def _store(tmp_path, bathroom: dict | None = None, **people: float) -> SpeakerStore:
    tmp_path.mkdir(exist_ok=True)
    db = open_db(tmp_path / "m.db")
    for i, (name, distance) in enumerate(people.items(), start=1):
        db.execute("INSERT INTO speakers(id, name, enrollment_count, created_at, updated_at) "
                   "VALUES (?, ?, 1, 0, 0)", (i, name))
        db.execute("INSERT INTO speaker_embeddings(speaker_id, embedding) VALUES (?, ?)",
                   (i, _embedding_to_blob(_at(distance, i))))
        if name in (bathroom or {}):
            db.execute(
                "INSERT INTO speaker_satellite_centroids"
                "(speaker_id, satellite_id, embedding, sample_count, updated_at) "
                "VALUES (?, 'bathroom', ?, 5, 0)",
                (i, _embedding_to_blob(_at(bathroom[name], i))))
    return SpeakerStore(conn=db, embedder=None, vad=None)


def _ask(store: SpeakerStore, **kwargs):
    return store.verify_embedding(VOICE, THRESHOLD, **{"accept_lead": True, **kwargs})


def test_clear_lead_makes_a_near_miss_a_match(tmp_path):
    store = _store(tmp_path, anna=0.42, ben=0.60, cleo=0.70)
    assert store.verify_embedding(VOICE, THRESHOLD).is_match is False
    result = _ask(store)
    assert (result.is_match, result.matched_speaker, result.by_lead) == (True, "anna", True)
    # What is reported stays the strict limit.
    assert result.threshold == pytest.approx(THRESHOLD)
    assert result.distance == pytest.approx(0.42, abs=1e-4)


def test_match_under_the_threshold_needs_no_lead(tmp_path):
    result = _ask(_store(tmp_path, anna=0.34, ben=0.36, cleo=0.70))
    assert (result.is_match, result.by_lead) == (True, False)


@pytest.mark.parametrize("people", [
    {"anna": 0.46, "ben": 0.80, "cleo": 0.90},  # too far away, whatever the lead
    {"anna": 0.42, "ben": 0.55, "cleo": 0.90},  # somebody else is close behind
    {"anna": 0.42, "ben": 0.90},                # nobody to compare with but one
    {"anna": 0.42},
])
def test_no_match_without_a_clear_lead(tmp_path, people):
    result = _ask(_store(tmp_path, **people))
    assert (result.is_match, result.matched_speaker, result.by_lead) == (False, None, False)


def test_voiceprint_of_the_room_cannot_make_the_lead_alone(tmp_path):
    """Only anna has one, so any voice in that room looks closer to her."""
    room = {"anna": 0.40}
    stranger = _store(tmp_path / "a", room, anna=0.62, ben=0.60, cleo=0.70)
    assert _ask(stranger, satellite_id="bathroom").is_match is False
    anna = _store(tmp_path / "b", room, anna=0.48, ben=0.60, cleo=0.70)
    result = _ask(anna, satellite_id="bathroom")
    assert (result.is_match, result.by_lead, result.used_satellite_profile) == (True, True, True)


def test_reach_does_not_add_to_an_adaptive_threshold(tmp_path):
    adaptive = {"speaker_thresholds": {"anna": 0.43}, "global_threshold": THRESHOLD}
    far = _store(tmp_path / "a", anna=0.47, ben=0.80, cleo=0.90)
    assert _ask(far, **adaptive).is_match is False
    near = _ask(_store(tmp_path / "b", anna=0.44, ben=0.80, cleo=0.90), **adaptive)
    assert (near.is_match, near.by_lead) == (True, True)
    assert near.threshold == pytest.approx(0.43)
    # Nor does a stricter one of their own take the reach away.
    strict = {"speaker_thresholds": {"anna": 0.30}, "global_threshold": THRESHOLD}
    assert _ask(_store(tmp_path / "c", anna=0.44, ben=0.80, cleo=0.90), **strict).by_lead


def test_music_in_the_room_moves_the_outer_limit_too(tmp_path):
    store = _store(tmp_path, anna=0.42, ben=0.70, cleo=0.80)
    assert _ask(store, tighten=0.02).is_match is True
    assert _ask(store, tighten=0.05).is_match is False


# --- the setting --------------------------------------------------------------


def test_rule_is_off_until_switched_on(tmp_path):
    handler = _setup(tmp_path).handler
    assert "accept_lead" not in handler._verify_kwargs()
    ctx = handler.context
    ctx.mqtt, ctx.ha = SimpleNamespace(connected=False), SimpleNamespace(configured=False)
    out = asyncio.run(patch_settings(SettingsPatch(enable_lead_match=True), ctx))
    assert out.enable_lead_match is True
    assert handler._verify_kwargs()["accept_lead"] is True


# --- a command recognised this way --------------------------------------------


def _command(tmp_path, *, lead: bool):
    s = _setup(tmp_path, require_match=True, extraction=False, auto_enroll=True)
    ctx = s.handler.context
    ctx.set_verify_threshold(THRESHOLD)
    ctx.set_enable_lead_match(lead)
    ctx.embedder = SimpleNamespace(embed_pcm=lambda pcm: VOICE)
    store = _store(tmp_path / "people", anna=0.42, ben=0.60, cleo=0.70)
    learned = []
    store.auto_enroll_embedding = lambda *args: learned.append(args)
    ctx.speakers = store
    _run(s.handler, _pcm(_tone(JONAS, 2.0)))
    [event] = ctx.recognition.list_events(limit=5)
    return s, event, learned


def test_command_goes_through_but_is_not_learned_from(tmp_path):
    s, event, learned = _command(tmp_path, lead=True)
    assert s.sent == ["Licht an"]
    assert (event.outcome, event.matched_speaker) == ("match", "anna")
    # Over the limit and a match: this is how the history tells it apart.
    assert event.distance > event.threshold
    assert s.published[-1]["is_known"] is True
    assert learned == []


def test_same_command_is_blocked_without_the_rule(tmp_path):
    s, event, _ = _command(tmp_path, lead=False)
    assert s.sent == [""]
    assert event.outcome == "blocked-no-match"


def test_threshold_suggestion_ignores_matches_by_the_lead(tmp_path):
    ctx = _setup(tmp_path).handler.context

    def log(outcome, distance, count):
        ctx.db.executemany(
            "INSERT INTO recognition_events(created_at, session_id, duration_sec, outcome, "
            "distance, threshold) VALUES (?, 's', 2, ?, ?, 0.35)",
            [(time.time(), outcome, distance)] * count)

    log("match", 0.20, 10)
    log("unknown-forwarded", 0.70, 10)
    before = asyncio.run(threshold_recommendation(ctx=ctx))
    log("match", 0.44, 10)
    after = asyncio.run(threshold_recommendation(ctx=ctx))
    assert (after.recommended, after.genuine_count) == (before.recommended, 10)


@pytest.mark.parametrize("distance, early", [(0.20, "anna"), (0.42, None)])
def test_early_match_never_rests_on_the_lead(tmp_path, distance, early):
    """It is made on the first second of speech, which is not enough for that."""
    handler = _setup(tmp_path).handler
    ctx = handler.context
    ctx.set_verify_threshold(THRESHOLD)
    ctx.set_enable_lead_match(True)
    ctx.embedder = SimpleNamespace(embed_pcm=lambda pcm: VOICE)
    ctx.speakers = _store(tmp_path / "people", anna=distance, ben=0.70, cleo=0.80)
    handler._reset_session_state()
    asyncio.run(handler._run_early_probe(_pcm(_tone(JONAS, 3.0))))
    assert handler._early_match == early
