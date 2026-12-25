"""Tests for backup and restore, and the threshold recommendation."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile

import numpy as np
import pytest
from fastapi import UploadFile

from murdock.api.routes_backup import (
    apply_settings,
    dump_settings,
    export_backup,
    restore_backup,
)
from murdock.api.routes_settings import recommend_threshold
from murdock.config import Settings
from murdock.core.audio import encode_wav
from murdock.core.context import AppContext
from murdock.core.db import open_db, set_setting
from murdock.core.speaker_store import STYLE_NORMAL, STYLE_WHISPER, SpeakerStore


# --- settings dump / apply ----------------------------------------------------


def test_settings_dump_apply_round_trip(tmp_path):
    src = open_db(tmp_path / "src.db")
    set_setting(src, "verify_threshold", "0.42")
    set_setting(src, "mqtt_host", "core-mosquitto")
    set_setting(src, "media_restrictions", '{"sat1": {"media_player.tv": 0.2}}')

    dumped = dump_settings(src)
    assert dumped["verify_threshold"] == "0.42"
    assert dumped["mqtt_host"] == "core-mosquitto"

    dst = open_db(tmp_path / "dst.db")
    n = apply_settings(dst, dumped)
    assert n == len(dumped)
    assert dump_settings(dst) == dumped


def test_apply_settings_skips_non_strings(tmp_path):
    dst = open_db(tmp_path / "dst.db")
    n = apply_settings(dst, {"good": "1", "bad": 5, 7: "x"})
    assert n == 1
    assert dump_settings(dst) == {"good": "1"}


# --- people and their voice samples ----------------------------------------------


class _Embedder:
    """One direction per kind of voice, told by the first byte."""

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        vector = np.zeros(192, dtype=np.float32)
        vector[pcm[0]] = 1.0
        return vector


def _speech(voice: int = 0) -> bytes:
    """Two seconds of it, 16 kHz mono."""
    return bytes([voice]) + bytes(2 * 2 * 16000 - 1)


def _people(tmp_path, name: str) -> SpeakerStore:
    return SpeakerStore(open_db(tmp_path / name), _Embedder(), vad=None)


def _context(people: SpeakerStore) -> AppContext:
    return AppContext(
        settings=Settings(), db=people.conn, embedder=None, vad=None,
        speakers=people, unknown=None, ha=None, mqtt=None, recognition=None,
    )


def _export(people: SpeakerStore) -> bytes:
    async def download():
        response = await export_backup(_context(people))
        return b"".join([chunk async for chunk in response.body_iterator])

    return asyncio.run(download())


def _restore(people: SpeakerStore, archive: bytes, mode: str = "merge"):
    return asyncio.run(restore_backup(
        file=UploadFile(io.BytesIO(archive), filename="backup.zip"),
        mode=mode, restore_settings=False, ctx=_context(people),
    ))


def test_whispered_samples_are_still_whispered_after_a_restore(tmp_path):
    """As normal ones they would pull the normal voiceprint their way."""
    old = _people(tmp_path, "old.db")
    for voice, style in [(0, STYLE_NORMAL), (1, STYLE_WHISPER)] * 2:
        old.enroll("Anna", _speech(voice), 2.0, style=style)

    new = _people(tmp_path, "new.db")
    result = _restore(new, _export(old))
    assert result.samples_imported == 4 and result.errors == []
    [anna] = new.list_speakers()
    assert new.whisper_profile_counts() == {anna.id: 2}
    [before], [after] = old.voiceprints(), new.voiceprints()
    assert after["centroid"] == pytest.approx(before["centroid"])


def test_a_backup_that_does_not_say_how_a_sample_was_spoken(tmp_path):
    """Every backup made before styles were saved. They count as normal."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"version": 2}))
        zf.writestr("speakers/Anna/sample_001_upload.wav", encode_wav(_speech()))
        zf.writestr("speakers/Anna/speaker.json", json.dumps({
            "name": "Anna", "ha_user_id": None, "role": "Familie",
            "samples": [{
                "filename": "sample_001_upload.wav", "source": "upload",
                "duration_sec": 2.0, "original_filename": "anna.wav",
                "satellite_id": "kitchen",
            }],
        }))

    people = _people(tmp_path, "new.db")
    result = _restore(people, archive.getvalue())
    assert result.samples_imported == 1 and result.errors == []
    [sample] = people.list_samples(people.get_speaker_by_name("Anna").id)
    assert sample["style"] == STYLE_NORMAL
    assert sample["satellite_id"] == "kitchen"


@pytest.mark.parametrize("mode", ["merge", "replace"])
def test_somebody_without_samples_comes_back_too(tmp_path, mode):
    """Set up already, samples to follow, or all of them deleted."""
    old = _people(tmp_path, "old.db")
    old.enroll("Anna", _speech(), 2.0, role="Admin", ha_user_id="ha-anna")
    old.create_speaker("Ben", role="Familie", ha_user_id="ha-ben")
    archive = _export(old)

    # "replace" deletes everybody first, here as well.
    people = old if mode == "replace" else _people(tmp_path, "new.db")
    result = _restore(people, archive, mode)
    assert result.speakers_created == 2 and result.errors == []
    assert [(p.name, p.role, p.ha_user_id, p.enrollment_count) for p in people.list_speakers()] == [
        ("Anna", "Admin", "ha-anna", 1), ("Ben", "Familie", "ha-ben", 0),
    ]


def test_somebody_whose_samples_are_missing_comes_back_without_them(tmp_path):
    people = _people(tmp_path, "m.db")
    people.enroll("Anna", _speech(), 2.0, role="Admin", ha_user_id="ha-anna")
    damaged = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(_export(people))) as whole, zipfile.ZipFile(damaged, "w") as zf:
        for name in whole.namelist():
            if not name.endswith(".wav"):
                zf.writestr(name, whole.read(name))

    result = _restore(people, damaged.getvalue(), "replace")
    assert len(result.errors) == 1 and "Missing audio" in result.errors[0]
    assert (result.speakers_created, result.samples_imported) == (1, 0)
    [anna] = people.list_speakers()
    assert (anna.name, anna.role, anna.ha_user_id) == ("Anna", "Admin", "ha-anna")


# --- threshold recommendation --------------------------------------------------


def _dists(mean, std, n, seed):
    rng = np.random.default_rng(seed)
    return list(np.clip(rng.normal(mean, std, n), 0.0, 2.0))


def test_reco_clean_separation():
    genuine = _dists(0.15, 0.03, 50, 1)
    impostor = _dists(0.60, 0.05, 30, 2)
    r = recommend_threshold(genuine, impostor, current=0.30)
    assert r["status"] == "ok"
    assert r["separation"] > 0
    # Recommendation lies in the gap between the two distributions.
    assert r["genuine_p95"] < r["recommended"] < r["impostor_p05"]


def test_reco_overlap_flagged():
    genuine = _dists(0.30, 0.08, 50, 3)
    impostor = _dists(0.35, 0.08, 50, 4)
    r = recommend_threshold(genuine, impostor, current=0.30)
    assert r["status"] == "overlap"
    assert r["separation"] < 0
    assert r["recommended"] is not None


def test_reco_insufficient_data():
    r = recommend_threshold([0.1] * 5, [0.6] * 2, current=0.30)
    assert r["status"] == "insufficient_data"
    assert "recommended" not in r or r.get("recommended") is None
    assert r["genuine_count"] == 5
    assert r["impostor_count"] == 2


def test_reco_clamped():
    # Pathologically low distances should still yield a sane floor.
    r = recommend_threshold([0.001] * 20, [0.02] * 10, current=0.30)
    assert r["recommended"] >= 0.05


# --- STT engine timings -------------------------------------------------------


def test_recognition_log_persists_stt_timings(tmp_path):
    """The A/B comparison needs speed, not just wording."""
    from murdock.core.db import open_db as _open
    from murdock.core.recognition_log import RecognitionLog

    log = RecognitionLog(_open(tmp_path / "t.db"))
    row_id = log.record(
        session_id="s1", satellite_id="sat1", duration_sec=2.0,
        outcome="match", matched_speaker="Jonas", transcript="hallo",
        transcript_ms=412.5,
    )
    assert row_id > 0
    ev = log.list_events(limit=1)[0]
    assert ev.transcript_ms == pytest.approx(412.5)
    # Shadows arrive later, one row per service.
    assert ev.shadows == []

    assert log.add_shadow_result(
        row_id, service_id=3, engine="MAI", transcript="hallo!", ms=1183.0,
    ) is True
    assert log.add_shadow_result(
        row_id, service_id=4, engine="Voxtral", transcript="", ms=None,
        error="HTTP 401",
    ) is True
    ev = log.list_events(limit=1)[0]
    assert [(x["engine"], x["transcript"], x["error"]) for x in ev.shadows] == [
        ("MAI", "hallo!", None), ("Voxtral", "", "HTTP 401"),
    ]
    assert ev.shadows[0]["ms"] == pytest.approx(1183.0)
    assert ev.shadows[1]["ms"] is None


def test_a_shadow_for_a_trimmed_event_is_dropped(tmp_path):
    from murdock.core.db import open_db as _open
    from murdock.core.recognition_log import RecognitionLog

    log = RecognitionLog(_open(tmp_path / "t2.db"))
    assert log.add_shadow_result(
        999999, service_id=1, engine="x", transcript="y", ms=1.0,
    ) is False


def test_clearing_the_log_clears_its_shadows(tmp_path):
    from murdock.core.db import open_db as _open
    from murdock.core.recognition_log import RecognitionLog

    conn = _open(tmp_path / "t4.db")
    log = RecognitionLog(conn)
    row_id = log.record(session_id="s", satellite_id=None, duration_sec=1.0, outcome="match")
    log.add_shadow_result(row_id, service_id=1, engine="x", transcript="y", ms=1.0)
    log.clear()
    assert conn.execute("SELECT COUNT(*) FROM shadow_results").fetchone()[0] == 0


def test_an_old_single_shadow_reads_like_the_new_ones(tmp_path):
    """Events logged before 0.11 keep their one shadow in the log view."""
    from murdock.core.db import open_db as _open
    from murdock.core.recognition_log import RecognitionLog

    conn = _open(tmp_path / "t5.db")
    log = RecognitionLog(conn)
    row_id = log.record(session_id="s", satellite_id=None, duration_sec=1.0, outcome="match")
    conn.execute(
        "UPDATE recognition_events SET shadow_transcript = ?, shadow_engine = ?, "
        "shadow_ms = ? WHERE id = ?", ("hallo", "voxtral:voxtral-small-latest", 900.0, row_id),
    )
    conn.commit()
    [shadow] = log.list_events(limit=1)[0].shadows
    assert shadow["engine"] == "voxtral:voxtral-small-latest"
    assert shadow["transcript"] == "hallo"
    assert shadow["ms"] == pytest.approx(900.0)


def test_recognition_api_exposes_timings(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from murdock.api.routes_recognition import list_events
    from murdock.core.db import open_db as _open
    from murdock.core.recognition_log import RecognitionLog

    db = _open(tmp_path / "t3.db")
    log = RecognitionLog(db)
    row_id = log.record(
        session_id="s1", satellite_id="sat1", duration_sec=1.0,
        outcome="match", matched_speaker="Jonas", transcript="hi",
        transcript_ms=300.0, weight=1.0, margin=0.2,
    )
    log.add_shadow_result(row_id, service_id=2, engine="Voxtral", transcript="hi", ms=900.0)

    ctx = SimpleNamespace(
        recognition=log,
        unknown=SimpleNamespace(map_sessions_to_samples=lambda ids: {}),
        # The log renders a room name where one was announced.
        satellite_label=lambda sid: sid or "",
    )
    out = asyncio.run(list_events(limit=10, outcome=None, speaker=None, ctx=ctx))
    ev = out.events[0]
    assert ev.transcript_ms == pytest.approx(300.0)
    assert ev.shadows[0]["engine"] == "Voxtral"
    assert ev.shadows[0]["ms"] == pytest.approx(900.0)
    assert ev.weight == pytest.approx(1.0)
    assert ev.margin == pytest.approx(0.2)
