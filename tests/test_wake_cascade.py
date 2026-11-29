"""The wake word cascade's parts: decisions, CTC matching, the two model
kinds and the model store — without real models (``onnxruntime`` sessions
are stood in for)."""

from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from wyoming_murdock import wake_cascade as wc
from wyoming_murdock.wake_cascade import (
    ACCEPTED,
    ERROR,
    REJECTED,
    SKIPPED,
    StageResult,
    decide,
    decide_early,
)

# vs-wake-word-ctc-v1 ids: s a t o r i, and h for "Hattori".
S, A, T, O, R, I, H = 38, 4, 40, 18, 35, 14, 27
BLANK = 1


def _r(sid, role, verdict, **kw):
    return StageResult(id=sid, kind="model", role=role, verdict=verdict, **kw)


# --- deciding ------------------------------------------------------------------


def test_one_required_refusal_refuses():
    verdict, by = decide([_r("a", "required", ACCEPTED), _r("b", "required", REJECTED,
                                                           reason="hattori")])
    assert verdict == REJECTED and by.id == "b"


def test_a_stage_that_could_not_judge_never_refuses():
    verdict, by = decide([_r("a", "required", ERROR), _r("b", "required", ACCEPTED)])
    assert verdict == ACCEPTED and by.id == "b"
    assert decide([_r("a", "required", ERROR)]) == (ACCEPTED, None)


def test_fallbacks_decide_in_order_only_when_no_required_stage_judged():
    results = [_r("a", "required", ERROR), _r("b", "fallback", SKIPPED),
               _r("c", "fallback", REJECTED), _r("d", "fallback", ACCEPTED)]
    verdict, by = decide(results)
    assert verdict == REJECTED and by.id == "c"
    # With a required judgement the fallbacks say nothing.
    assert decide([_r("a", "required", ACCEPTED), _r("c", "fallback", REJECTED)])[0] == ACCEPTED


def test_advisory_stages_decide_nothing():
    assert decide([_r("a", "advisory", REJECTED)]) == (ACCEPTED, None)


def test_the_verdict_goes_out_as_soon_as_it_is_certain():
    stages = [{"id": "a", "role": "required"}, {"id": "b", "role": "required"},
              {"id": "c", "role": "fallback"}, {"id": "x", "role": "advisory"}]
    assert decide_early(stages, {}) is None
    # A refusal needs nobody else.
    assert decide_early(stages, {"b": _r("b", "required", REJECTED)})[0] == REJECTED
    # An acceptance waits for the other required stage, not for the fallback
    # or the advisory one.
    assert decide_early(stages, {"a": _r("a", "required", ACCEPTED)}) is None
    done = {"a": _r("a", "required", ACCEPTED), "b": _r("b", "required", ERROR)}
    assert decide_early(stages, done)[0] == ACCEPTED
    # Nobody required could judge: the fallback is waited for.
    done = {"a": _r("a", "required", ERROR), "b": _r("b", "required", SKIPPED)}
    assert decide_early(stages, done) is None
    done["c"] = _r("c", "fallback", REJECTED)
    assert decide_early(stages, done)[0] == REJECTED


# --- CTC -----------------------------------------------------------------------


def _logits(tokens, conf=10.0, frames=64):
    """Frame-wise logits spelling ``tokens``, blanks between them."""
    out = np.full((frames, 52), -5.0, dtype=np.float32)
    out[:, BLANK] = 5.0
    frame = 8
    for token in tokens:
        out[frame:frame + 3, BLANK] = -5.0
        out[frame:frame + 3, token] = conf
        frame += 5
    return out


def test_greedy_decode_collapses_runs_and_drops_blanks():
    ids, confs = wc.ctc_greedy(_logits([S, A, T, O, R, I]))
    assert ids == [S, A, T, O, R, I] and confs == [10.0] * 6


def test_match_needs_the_anchor_phonemes():
    target, anchors = [S, A, T, O, R, I], [0, 2, 5]
    assert wc.ctc_match_confidence([S, A, T, O, R, I], [9.0] * 6, target, anchors) == 9.0
    # One substitution away, anchors kept: "sadori".
    assert wc.ctc_match_confidence([S, A, 24, O, R, I], [9.0] * 6, target, anchors) == -math.inf
    assert wc.ctc_match_confidence([S, A, T, 7, R, I], [9.0] * 6, target, anchors) == 9.0
    # "hattori" lacks the s it is anchored on.
    assert wc.ctc_match_confidence([H, A, T, O, R, I], [9.0] * 6, target, anchors) == -math.inf
    # Two symbols after it fit (one edit, one trailing); three do not.
    assert wc.ctc_match_confidence([S, A, T, O, R, I, A, T], [9.0] * 8, target,
                                   anchors) == 9.0
    assert wc.ctc_match_confidence([S, A, T, O, R, I, A, T, O], [9.0] * 9, target,
                                   anchors) == -math.inf


# --- vsWakeWord ----------------------------------------------------------------


_MANIFEST = {
    "name": "satori", "format": "vs-wake-word-ctc-v1",
    "feature_config": {"sample_rate": 16000, "frame_samples": 400, "hop_samples": 160,
                       "n_fft": 512, "n_mels": 40, "f_min": 80.0, "f_max": 7600.0,
                       "log_floor": 1e-6, "window_cmn": False, "frames": 128},
    "ctc": {"blank_id": 1, "pad_id": 0, "wake_word_targets": [[S, A, T, O, R, I]],
            "wake_word_target_phonemes": [["s", "a", "t", "o", "r", "i"]],
            "wake_word_trail_tolerance": 1, "target_max_edit_distance": [1],
            "target_min_matched_confidence": [8.0], "wake_word_target_anchors": [[0, 2, 5]]},
    "runtime": {"required_hits": 2, "high_confidence_bypass": 10.5,
                "high_confidence_bypass_min_hits": 1},
}


class _VsSession:
    """Answers every window with the same logits; counts the windows."""

    def __init__(self, logits):
        self.logits = logits
        self.windows = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=[1, 128, 40])]

    def run(self, _outputs, feeds):
        window = feeds["input"]
        assert window.shape == (1, 128, 40) and window.dtype == np.float32
        self.windows.append(window)
        return [self.logits[None]]


def _audio(seconds=2.8):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(seconds * 16000)) * 3000).astype(np.int16)


def test_vswakeword_accepts_its_phonemes_in_enough_windows():
    session = _VsSession(_logits([S, A, T, O, R, I], conf=9.0))
    model = wc.VsWakeWordModel(_MANIFEST, session)
    score = model.score(_audio())
    assert score.accepted and score.score == 9.0 and score.threshold == 8.0
    assert score.frames == 2
    # 2.8 s of audio: one 1.3 s window per 80 ms.
    assert len(session.windows) == score.detail["windows"] == 19
    assert not model.score(_audio(), threshold=9.5).accepted


def test_vswakeword_high_confidence_needs_one_window_only():
    model = wc.VsWakeWordModel(_MANIFEST, _VsSession(_logits([S, A, T, O, R, I], conf=11)))
    assert model.score(_audio(1.3), frames=50).accepted   # the bypass


def test_vswakeword_refuses_hattori():
    model = wc.VsWakeWordModel(_MANIFEST, _VsSession(_logits([H, A, T, O, R, I])))
    score = model.score(_audio())
    assert not score.accepted and score.score is None


def test_vswakeword_manifests_it_cannot_run_are_refused():
    with pytest.raises(ValueError):
        wc.VsWakeWordModel({**_MANIFEST, "feature_config": {**_MANIFEST["feature_config"],
                                                            "window_cmn": True}},
                           _VsSession(_logits([S])))
    with pytest.raises(ValueError):
        wc.VsWakeWordModel({**_MANIFEST, "ctc": {**_MANIFEST["ctc"], "wake_word_targets": []}},
                           _VsSession(_logits([S])))


def test_the_log_mel_front_end_is_vswakewords():
    """The filterbank is triangular, area-normalised and covers 80–7600 Hz."""
    fb = wc._mel_filterbank(40, 512, 16000, 80.0, 7600.0)
    assert fb.shape == (40, 257)
    assert fb[:, :2].sum() == 0 and fb[:, 245:].sum() == 0
    assert (fb >= 0).all() and (fb.max(axis=1) > 0).all()


# --- openWakeWord --------------------------------------------------------------


class _Mel:
    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=["batch_size", "samples"])]

    def run(self, _outputs, feeds):
        x = feeds["input"]
        frames = (x.shape[1] - 512) // 160 + 1
        return [np.zeros((1, 1, frames, 32), dtype=np.float32)]


class _Emb:
    def get_inputs(self):
        return [SimpleNamespace(name="input_1", shape=[None, 76, 32, 1])]

    def run(self, _outputs, feeds):
        x = feeds["input_1"]
        assert x.shape[1:] == (76, 32, 1)
        return [np.zeros((x.shape[0], 1, 1, 96), dtype=np.float32)]


class _Classifier:
    def __init__(self, scores):
        self.scores = scores
        self.batches = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=["batch_size", 16, 96])]

    def run(self, _outputs, feeds):
        x = feeds["input"]
        assert x.shape[1:] == (16, 96)
        self.batches.append(x.shape[0])
        return [np.asarray(self.scores[: x.shape[0]], dtype=np.float32).reshape(-1, 1)]


def test_openwakeword_slides_its_two_second_window():
    classifier = _Classifier([0.2, 0.97, 0.4] + [0.1] * 20)
    model = wc.OpenWakeWordModel(classifier, wc.OwwFrontend(_Mel(), _Emb()))
    one = model.score(_audio(2.8), threshold=0.95)
    assert one.accepted and one.score == pytest.approx(0.97, abs=1e-4)
    # 2.8 s: 277 mel frames, 26 embeddings, 11 classifier windows.
    assert classifier.batches == [11]
    # Two frames in a row are not there.
    assert not model.score(_audio(2.8), threshold=0.95, frames=2).accepted


def test_short_audio_is_padded_so_each_model_sees_several_positions():
    """A satellite's 1–1.5 s of wake word audio would give one position."""
    classifier = _Classifier([0.6] * 6)
    model = wc.OpenWakeWordModel(classifier, wc.OwwFrontend(_Mel(), _Emb()))
    assert model.score(_audio(1.0)).accepted
    assert classifier.batches == [6]
    session = _VsSession(_logits([S, A, T, O, R, I], conf=9.0))
    assert wc.VsWakeWordModel(_MANIFEST, session).score(_audio(1.3)).accepted
    assert len(session.windows) == 6


def test_padding_is_quiet_noise_not_silence():
    loud = _audio(1.0)
    padded = wc.pad_front(loud, 32000)
    assert len(padded) == 32000 and (padded[-16000:] == loud).all()
    fill = padded[:16000].astype(np.float64)
    assert 0 < np.sqrt((fill ** 2).mean()) < 1.5 * np.std(loud.astype(np.float64))
    assert (wc.pad_front(loud, 100) == loud).all()


def test_openwakeword_without_its_front_end_says_so():
    model = wc.OpenWakeWordModel(_Classifier([0.9]), None)
    with pytest.raises(RuntimeError):
        model.score(_audio())


def test_the_analysis_window_reaches_past_the_detection():
    pcm = np.arange(5 * 16000, dtype=np.int16).tobytes()   # 5 s
    window = wc.analysis_window(pcm, wake_word_audio_ms=4000, tail_ms=300)
    assert len(window) == (2500 + 300) * 16 and window[0] == 1500 * 16
    short = wc.analysis_window(pcm[: 1000 * 32], wake_word_audio_ms=1000, tail_ms=300)
    assert len(short) == 1000 * 16


# --- the store -------------------------------------------------------------------


def _store(tmp_path, sessions):
    def factory(data: bytes):
        return sessions[data]

    async def no_fetch(url):
        raise OSError("offline")

    return wc.ModelStore(tmp_path / "wake_models", session_factory=factory, fetch=no_fetch)


def _run(coro):
    return asyncio.run(coro)


def test_a_vswakeword_upload_is_its_onnx_and_its_manifest(tmp_path):
    session = _VsSession(_logits([S, A, T, O, R, I], conf=9.0))
    store = _store(tmp_path, {b"vs-onnx": session})
    meta = _run(store.add([("satori.onnx", b"vs-onnx"),
                           ("satori.json", json.dumps(_MANIFEST).encode())]))
    assert meta["kind"] == "vsww" and meta["wake_word"] == "satori" and meta["loaded"]
    assert meta["threshold"] == 8.0 and meta["frames"] == 2
    # It survives a restart.
    again = _store(tmp_path, {b"vs-onnx": session})
    assert again.get(meta["id"]) is not None and again.list()[0]["id"] == meta["id"]
    assert again.remove(meta["id"]) and again.list() == []


def test_an_openwakeword_upload_waits_for_its_front_end(tmp_path):
    store = _store(tmp_path, {b"oww": _Classifier([0.9])})
    meta = _run(store.add([("satori_production.onnx", b"oww")]))
    assert meta["kind"] == "oww" and meta["wake_word"] == "satori"
    assert not meta["loaded"] and "front end" in meta["error"]
    assert store.needs_frontend()
    assert "offline" in store.frontend_error


def test_the_front_end_is_fetched_once_and_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(wc, "OWW_FRONTEND", {
        "melspectrogram.onnx": ("u1", wc._sha256(b"mel")),
        "embedding_model.onnx": ("u2", wc._sha256(b"emb")),
    })
    fetched = []

    async def fetch(url):
        fetched.append(url)
        return {"u1": b"mel", "u2": b"emb"}[url]

    sessions = {b"mel": _Mel(), b"emb": _Emb(), b"oww": _Classifier([0.9])}
    store = wc.ModelStore(tmp_path / "wake_models", session_factory=lambda d: sessions[d],
                          fetch=fetch)
    meta = _run(store.add([("satori_production.onnx", b"oww")]))
    assert fetched == ["u1", "u2"]
    assert store.describe(meta["id"])["loaded"] and store.frontend is not None
    # A restart finds it on disk.
    again = wc.ModelStore(tmp_path / "wake_models", session_factory=lambda d: sessions[d],
                          fetch=fetch)
    assert again.get(meta["id"]) is not None and fetched == ["u1", "u2"]


def test_uploads_it_cannot_use_are_refused_with_the_reason(tmp_path):
    store = _store(tmp_path, {b"other": SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="x", shape=[1, 3, 40])])})
    with pytest.raises(ValueError, match="microWakeWord"):
        _run(store.add([("satori.tflite", b"tflite"), ("satori.json", b"{}")]))
    with pytest.raises(ValueError, match="openWakeWord"):
        _run(store.add([("other.onnx", b"other")]))
    with pytest.raises(ValueError, match="one model"):
        _run(store.add([("satori.json", json.dumps(_MANIFEST).encode())]))


# --- cascade configs ---------------------------------------------------------------


def test_a_cascade_is_checked_and_its_stages_named(tmp_path):
    config = wc.CascadeConfig(tmp_path / "cascade.json")
    saved = config.set("Satori", {"phrase": "Satori", "stages": [
        {"kind": "model", "model": "satori-vsww-1", "role": "required", "threshold": 8.5},
        {"kind": "remote", "source": "de", "role": "advisory"},
        {"kind": "voice", "role": "off"},
    ]}, sources=("en", "de"))
    assert saved["id"] == "satori"
    assert [s["id"] for s in saved["stages"]] == ["model:satori-vsww-1", "remote:de", "voice"]
    assert wc.CascadeConfig(tmp_path / "cascade.json").words["satori"] == saved
    for bad in ({"stages": [{"kind": "remote", "source": "fr"}]},
                {"stages": [{"kind": "model"}]},
                {"stages": [{"kind": "voice"}, {"kind": "voice"}]},
                {"stages": [{"kind": "voice", "role": "maybe"}]}):
        with pytest.raises(ValueError):
            config.set("satori", bad, sources=("en", "de"))
