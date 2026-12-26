"""Judged wake words are kept to train on.

The proxy deletes all but its newest recordings. What somebody listened to
and judged must outlive that, under the right label, and must come out in a
form a training can use.
"""

from __future__ import annotations

import asyncio
import io
import json
import wave
import zipfile

from murdock.core.wake_dataset import WakeDataset
from test_wake_review import CLEAR, _review_api, _run


def _wav(path, seconds=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * int(16000 * seconds))
    return path


def _kept(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.wav"))


def _judging(tmp_path, *rows):
    proxy, api = _review_api(tmp_path, rows, ())
    for row in rows:
        _wav(proxy.runs_dir / row["clip"])
    return proxy, api, lambda client, clip, label: client.put(
        f"/api/wake/review/{clip}", json={"label": label})


def test_a_judged_recording_is_kept_by_what_was_said_about_it(tmp_path):
    proxy, api, judge = _judging(
        tmp_path, _run(CLEAR, clip="a.wav", wake_word_audio_ms=1800, satellite_id="assist_satellite.x"),
        _run(clip="b.wav", wake_word="Okay Nabu"))
    folder = proxy.dataset.folder
    with api as client:
        judge(client, "a.wav", "wake")
        judge(client, "b.wav", "false")
        assert _kept(folder) == ["okay_nabu/negative/b.wav", "satori/positive/a.wav"]
        about = json.loads((folder / "satori/positive/a.json").read_text(encoding="utf-8"))
        assert (about["label"], about["wake_word_ms"], about["satellite_id"]) == (
            "wake", 1800, "assist_satellite.x")
        assert about["checks"][0]["score"] == 11.0
        # Changed one's mind, and taken back.
        judge(client, "a.wav", "false")
        assert _kept(folder) == ["okay_nabu/negative/b.wav", "satori/negative/a.wav"]
        assert json.loads((folder / "satori/negative/a.json").read_text())["label"] == "false"
        judge(client, "a.wav", None)
        assert _kept(folder) == ["okay_nabu/negative/b.wav"]
        assert not list(folder.rglob("a.json"))


def test_it_outlives_the_recording_it_came_from(tmp_path):
    proxy, api, judge = _judging(tmp_path, _run(clip="a.wav"))
    with api as client:
        judge(client, "a.wav", "wake")
        (proxy.runs_dir / "a.wav").unlink()
        assert _kept(proxy.dataset.folder) == ["satori/positive/a.wav"]
        # Even judged anew then.
        judge(client, "a.wav", "false")
        assert _kept(proxy.dataset.folder) == ["satori/negative/a.wav"]


def test_what_was_judged_earlier_is_kept_at_the_next_start(tmp_path):
    proxy, _, _ = _judging(tmp_path, _run(clip="a.wav", label="wake"),
                           _run(clip="b.wav", label="false"), _run(clip="c.wav"))
    (proxy.runs_dir / "b.wav").unlink()
    asyncio.run(proxy.keep_judged())
    assert _kept(proxy.dataset.folder) == ["satori/positive/a.wav"]
    assert proxy.dataset.collect(proxy.history(), proxy.runs_dir) == 0


def test_the_download_holds_every_recording_and_what_is_known_of_it(tmp_path):
    proxy, api, judge = _judging(tmp_path, _run(clip="a.wav"), _run(clip="b.wav"), _run(clip="c.wav"))
    with api as client:
        assert client.get("/api/wake/dataset").json() == {"words": [], "bytes": 0}
        for clip, label in (("a.wav", "wake"), ("b.wav", "false"), ("c.wav", "false")):
            judge(client, clip, label)
        summary = client.get("/api/wake/dataset").json()
        assert summary["words"] == [{"wake_word": "satori", "wake": 1, "false": 2}]
        assert summary["bytes"] > 3 * 32000
        res = client.get("/api/wake/dataset/download")
        assert "murdock_wake_words_" in res.headers["content-disposition"]
    archive = zipfile.ZipFile(io.BytesIO(res.content))
    assert sorted(archive.namelist()) == [
        "labels.jsonl", "satori/negative/b.wav", "satori/negative/c.wav", "satori/positive/a.wav"]
    listed = [json.loads(line) for line in archive.read("labels.jsonl").splitlines()]
    assert {row["file"]: row["label"] for row in listed} == {
        "satori/positive/a.wav": "wake", "satori/negative/b.wav": "false",
        "satori/negative/c.wav": "false"}
    assert listed[0]["seconds"] == 1.0 and listed[0]["sample_rate"] == 16000


def test_a_broken_recording_does_not_spoil_the_download(tmp_path):
    proxy, _, _ = _judging(tmp_path, _run(clip="a.wav", label="wake"), _run(clip="b.wav", label="wake"))
    proxy.dataset.collect(proxy.history(), proxy.runs_dir)
    (proxy.dataset.folder / "satori/positive/b.wav").write_bytes(b"RIFF")
    assert proxy.dataset.write_zip(io.BytesIO()) == 1


def test_nothing_is_kept_without_a_folder(tmp_path):
    dataset = WakeDataset(None)
    assert dataset.update(_run(clip="a.wav", label="wake"), tmp_path / "a.wav") is False
    assert dataset.summary() == {"words": [], "bytes": 0}
