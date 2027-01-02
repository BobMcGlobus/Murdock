"""What is learned from commands has its own places per satellite."""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_transcript_audio import JONAS, _pcm, _run, _setup, _tone

from murdock.api.app import create_app
from murdock.api.auth import ApiAuth
from murdock.config import Settings
from murdock.core import speaker_store
from murdock.core.audio import encode_wav
from murdock.core.context import AppContext
from murdock.core.db import open_db
from murdock.core.speaker_store import SpeakerStore
from murdock.core.unknown_store import UnknownStore

CAP = 5


class _Embedder:
    """The same voice every time; counts how often it is asked."""

    def __init__(self):
        self.calls = 0

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        self.calls += 1
        return np.eye(192, dtype=np.float32)[0]


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A store with one person, whose samples are as good as ``quality`` says."""
    db = open_db(tmp_path / "m.db")
    db.execute("INSERT INTO speakers(id, name, enrollment_count, created_at, updated_at) "
               "VALUES (1, 'anna', 0, 0, 0)")
    s = SpeakerStore(conn=db, embedder=_Embedder(), vad=None)
    s.quality = 0.8
    s.recordings = 0

    def score(*_args, **_kwargs):
        if s.quality is None:
            raise RuntimeError("no score")
        return SimpleNamespace(composite=s.quality)

    monkeypatch.setattr(speaker_store, "score_sample", score)
    return s


def _learn(store, satellite, quality=0.8, cap=CAP) -> bool:
    store.quality = quality
    store.recordings += 1  # no two recordings are the same
    audio = store.recordings.to_bytes(2, "little") * 16000
    return store.auto_enroll_embedding(1, None, audio, 1.0, cap, satellite)


def _kept(store, satellite) -> list:
    return [r["quality_score"] for r in store.conn.execute(
        "SELECT quality_score FROM speaker_samples WHERE satellite_id IS ? ORDER BY id",
        (satellite,))]


def test_a_full_satellite_leaves_the_others_their_places(store):
    for _ in range(CAP):
        assert _learn(store, "living_room", 0.9)
    assert _learn(store, "bathroom", 0.5)
    assert _kept(store, "living_room") == [0.9] * CAP
    assert _kept(store, "bathroom") == [0.5]


def test_three_commands_make_a_voiceprint_of_the_satellite(store):
    def satellites():
        return [r["satellite_id"] for r in store.conn.execute(
            "SELECT satellite_id FROM speaker_satellite_centroids")]

    _learn(store, "bathroom")
    _learn(store, "bathroom")
    assert satellites() == []
    _learn(store, "bathroom")
    assert satellites() == ["bathroom"]


def test_only_a_better_sample_replaces_one_of_its_own_satellite(store):
    _learn(store, "bathroom", 0.1)
    for quality in (0.6, 0.9, 0.9, 0.9, 0.9):
        _learn(store, "living_room", quality)
    assert _learn(store, "living_room", 0.5) is False
    assert _kept(store, "living_room") == [0.6, 0.9, 0.9, 0.9, 0.9]
    assert _learn(store, "living_room", 0.7) is True
    assert _kept(store, "living_room") == [0.9, 0.9, 0.9, 0.9, 0.7]
    assert _kept(store, "bathroom") == [0.1]


def test_samples_from_before_are_kept_beyond_the_cap(store):
    for _ in range(10):
        _learn(store, "study", 0.9, cap=20)
    assert _learn(store, "study", 0.95) is True
    assert sorted(_kept(store, "study")) == [0.9] * 9 + [0.95]


def test_commands_of_an_unknown_satellite_share_their_places(store):
    for _ in range(CAP):
        assert _learn(store, None, 0.9)
    assert _learn(store, None, 0.8) is False
    assert len(_kept(store, None)) == CAP


def test_without_a_score_the_oldest_goes(store):
    for quality in (0.9, 0.8, 0.8, 0.8, 0.8):
        _learn(store, "bathroom", quality)
    assert _learn(store, "bathroom", None) is True
    assert _kept(store, "bathroom") == [0.8, 0.8, 0.8, 0.8, None]


@pytest.mark.parametrize("quality", [0.9, None])
def test_no_places_means_nothing_is_learned(store, quality):
    assert _learn(store, "bathroom", quality, cap=0) is False
    assert _kept(store, "bathroom") == []


def test_a_recording_is_embedded_once(store, monkeypatch):
    monkeypatch.setattr(speaker_store, "_MAX_CACHED_EMBEDDINGS", 4)
    for n in range(1, 5):
        _learn(store, "bathroom")
        assert store.embedder.calls == n
    # What is kept in memory is bounded; the voiceprint is complete anyway.
    _learn(store, "bathroom")
    assert len(store._sample_embeddings) <= 4
    assert store.conn.execute("SELECT enrollment_count FROM speakers").fetchone()[0] == CAP


class _LockProbe(_Embedder):
    """Notes whether somebody else could use the store while it embeds."""

    def __init__(self):
        super().__init__()
        self.lock = None
        self.free = []

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        def probe():
            free = self.lock.acquire(blocking=False)
            if free:
                self.lock.release()
            self.free.append(free)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return super().embed_pcm(pcm)


@pytest.mark.parametrize("change", [
    lambda s: _learn(s, "bathroom"),
    lambda s: s.enroll("anna", b"\x07\x00" * 16000, 1.0),
    lambda s: s.enroll_many("anna", [b"\x07\x00" * 16000, b"\x08\x00" * 16000]),
    lambda s: s.delete_sample(1),
], ids=["learn", "enroll", "enroll_many", "delete"])
def test_nobody_waits_while_samples_are_embedded(store, change):
    for _ in range(3):
        _learn(store, "study")
    # As after a restart: no embedding is known.
    store._sample_embeddings.clear()
    store.embedder = _LockProbe()
    store.embedder.lock = store._lock
    change(store)
    assert len(store.embedder.free) >= 3
    assert all(store.embedder.free)


def test_samples_come_and_go_through_the_web_interface(store, tmp_path):
    store.quality = None  # only the number is faked here, the page wants the details
    unknown = UnknownStore(store.conn)
    ctx = AppContext(
        settings=Settings(), db=store.conn, embedder=store.embedder, vad=None,
        speakers=store, unknown=unknown, ha=None, mqtt=None, recognition=None,
    )
    auth = ApiAuth(tmp_path, env_token="secret", under_supervisor=False)
    client = TestClient(create_app(ctx, auth=auth), headers={"Authorization": "Bearer secret"})
    pcm = b"\x07\x00" * 16000
    heard = [unknown.record(f"s{n}", pcm, np.eye(192, dtype=np.float32)[0], 1.0, 0.5)
             for n in range(2)]

    added = client.post("/api/speakers/enroll", data={"name": "anna"},
                        files={"audio": ("a.wav", encode_wav(pcm), "audio/wav")})
    assert added.status_code == 200, added.text
    one = client.post(f"/api/unknown/{heard[0]}/assign", json={"speaker_name": "anna"})
    assert one.json()["total_samples"] == 2
    many = client.post("/api/unknown/bulk-assign",
                       json={"speaker_name": "anna", "sample_ids": [heard[1]]})
    assert many.json()["total_samples"] == 3 and many.json()["errors"] == []

    gone = f"/api/speakers/samples/{added.json()['sample_id']}"
    assert client.delete(gone).json() == {"deleted": True}
    assert client.delete(gone).status_code == 404
    assert store.get_speaker(1).enrollment_count == 2


@pytest.mark.parametrize("learned, line", [
    (True, "Auto-enrolled for Jonas"), (False, "Not learned from: Jonas"),
])
def test_the_log_says_whether_a_command_was_learned_from(tmp_path, caplog, learned, line):
    s = _setup(tmp_path, require_match=True, extraction=False, auto_enroll=True)
    s.handler.context.speakers.auto_enroll_embedding = lambda *args: learned
    s.handler.context.settings.auto_enroll_min_distance = 0.0
    with caplog.at_level(logging.INFO, logger="murdock.wyoming.handler"):
        _run(s.handler, _pcm(_tone(JONAS, 2.0)))
    said = [r.getMessage() for r in caplog.records
            if "Auto-enrolled for" in r.getMessage() or "Not learned" in r.getMessage()]
    assert len(said) == 1 and line in said[0]
