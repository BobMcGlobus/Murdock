"""Grouping the recordings of unknown voices: ``GET /api/unknown/clusters``."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

from murdock.api.routes_unknown import unknown_clusters
from murdock.core.db import open_db
from murdock.core.unknown_store import UnknownStore


def _heard(store, voice, satellite_id, whisper_score=None):
    """A recording of the unknown voice with this number."""
    embedding = np.zeros(192, dtype=np.float32)
    embedding[voice] = 1.0
    return store.record(
        session_id="s", pcm_bytes=bytes(32000), embedding=embedding,
        duration_sec=1.0, best_distance=0.6, satellite_id=satellite_id,
        whisper_score=whisper_score,
    )


def test_recordings_of_one_voice_come_back_as_a_group(tmp_path):
    store = UnknownStore(open_db(tmp_path / "m.db"))
    alone = _heard(store, 1, "bath")
    spoken = _heard(store, 0, "kitchen", whisper_score=0.12)
    whispered = _heard(store, 0, "hall", whisper_score=0.87)

    found = asyncio.run(unknown_clusters(ctx=SimpleNamespace(unknown=store))).clusters
    assert [{m.sample_id for m in c.members} for c in found] == [{spoken, whispered}, {alone}]
    # What assigning the group goes by, to file each one as spoken or whispered.
    assert {m.sample_id: m.whisper_score for c in found for m in c.members} == {
        spoken: 0.12, whispered: 0.87, alone: None,
    }
