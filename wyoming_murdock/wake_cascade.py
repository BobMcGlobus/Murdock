"""The wake word check Murdock runs itself: a cascade of stages per wake word.

A satellite's detector is small and runs on every frame, so it fires on
things that only sound like its wake word: "Hattori" for "Satori", "okay,
na du" for "Okay Nabu", the television. When Home Assistant sends the
audio the satellite buffered before its detection, Murdock can look again,
with models the satellite could never afford, before the command goes on.

Per wake word there is a list of **stages**, each with a **role**:

* ``required`` — must accept; one refusal refuses the wake word.
* ``fallback`` — decides only when no required stage could judge (its
  verifier unreachable, its model missing), in the order listed.
* ``advisory`` — judged and logged, decides nothing.
* ``off`` — kept in the list, not run.

All stages run at once; the verdict goes out as soon as it is certain, and
a stage that is broken, missing or too slow never refuses a wake word — a
satellite that stops answering its name is worse than one false alarm.

Stage kinds:

* ``model`` — an uploaded model, run here: **vsWakeWord** (a phoneme CTC
  model, ``.onnx`` with its ``vs-wake-word-ctc-v1`` manifest) or
  **openWakeWord** (a classifier ``.onnx`` on openWakeWord's shared
  front end, which Murdock fetches once).
* ``remote`` — a Voice Support app (``en``: the official one, ``de``: the
  German build) asked the same question over its own protocol.
* ``voice`` — the wake word voiceprints: whose voice said it.

Everything here is synchronous number crunching and plain data; the proxy
(``wake_proxy``) runs it in threads and owns the sockets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import numpy as np

_LOGGER = logging.getLogger("murdock.wake_cascade")

_RATE = 16000
_BYTES_PER_MS = 32

ROLE_REQUIRED, ROLE_FALLBACK, ROLE_ADVISORY, ROLE_OFF = (
    "required", "fallback", "advisory", "off",
)
ROLES = (ROLE_REQUIRED, ROLE_FALLBACK, ROLE_ADVISORY, ROLE_OFF)
KIND_MODEL, KIND_REMOTE, KIND_VOICE = "model", "remote", "voice"
KINDS = (KIND_MODEL, KIND_REMOTE, KIND_VOICE)
ACCEPTED, REJECTED = "accepted", "rejected"
#: Whether every required stage has to accept, or one of them is enough.
RULE_ALL, RULE_ANY = "all", "any"
RULES = (RULE_ALL, RULE_ANY)
#: Results that are not a judgement: they never refuse a wake word.
SKIPPED, ERROR, TIMEOUT = "skipped", "error", "timeout"
JUDGED = (ACCEPTED, REJECTED)

MODEL_VSWW, MODEL_OWW = "vsww", "oww"
VSWW_FORMAT = "vs-wake-word-ctc-v1"

#: How much audio after the satellite's detection the models hear. A
#: detector fires near the end of the wake word, sometimes before its last
#: syllable, and openWakeWord models are trained with the word ending
#: 80–320 ms before the end of their window.
DEFAULT_TAIL_MS = 300
MAX_TAIL_MS = 1000
#: How far back before the detection a model looks for the wake word.
SEARCH_MS = 2500
_MAX_STAGES = 8
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

#: openWakeWord's shared front end (Apache-2.0), the same files its own
#: package downloads. Pinned: a classifier is only right on these.
OWW_FRONTEND = {
    "melspectrogram.onnx": (
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
        "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    ),
    "embedding_model.onnx": (
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
        "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    ),
}
_OWW_WINDOW_SAMPLES = 32000   # 2.0 s: 16 embeddings, the classifier's input
_OWW_EMBEDDINGS = 16
_OWW_MEL_WINDOW = 76
_OWW_MEL_STEP = 8
#: A model sees at least this many positions of its window, 80 ms apart. A
#: satellite's 1–1.5 s of wake word audio fills one window at most, which
#: then has to catch the word exactly where training put it; on the Satori
#: holdout one position cost openWakeWord 5 of 30 real wake words at 0.95,
#: six cost none.
_MIN_POSITIONS = 6
_STEP_SAMPLES = 1280


def pad_front(samples: np.ndarray, length: int) -> np.ndarray:
    """Audio shorter than ``length``, lengthened at the front with noise at
    the level of its own quieter moments — not digital silence, which no
    microphone delivers and which separated Satori from Hattori less well."""
    samples = samples.astype(np.int16, copy=False)
    if len(samples) >= length:
        return samples
    blocks = samples[: len(samples) // 1600 * 1600].astype(np.float64).reshape(-1, 1600)
    level = (float(np.percentile(np.sqrt((blocks ** 2).mean(axis=1)), 20))
             if len(blocks) else 0.0)
    fill = np.random.default_rng(0).standard_normal(length - len(samples)) * level
    return np.concatenate([np.clip(fill, -32768, 32767).astype(np.int16), samples])


def normalize_wake_word(name: Optional[str]) -> str:
    """"Okay Nabu", "okay-nabu" and "okay_nabu" are one wake word — the
    same rule as Home Assistant's and the app's."""
    lowered = (name or "").lower().replace("-", "_").replace(" ", "_")
    return "".join(c for c in lowered if c.isalnum() or c == "_")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _onnx_session(data: bytes):
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Small models, run a few times per wake word: one thread each keeps
    # them from fighting the speaker model and the event loop for cores.
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(data, sess_options=options,
                                providers=["CPUExecutionProvider"])


def _finite(value: float) -> Optional[float]:
    return None if value is None or not math.isfinite(value) else round(float(value), 4)


# ---------------------------------------------------------------------------
# What a stage said
# ---------------------------------------------------------------------------


@dataclass
class ModelScore:
    accepted: bool
    #: The figure the threshold is compared with (for a model that needs
    #: several frames in a row: the weakest of the best run of them).
    score: Optional[float] = None
    #: The single best frame.
    peak: Optional[float] = None
    threshold: Optional[float] = None
    frames: int = 1
    detail: dict = field(default_factory=dict)


@dataclass
class StageResult:
    id: str
    kind: str
    role: str
    verdict: str = SKIPPED
    score: Optional[float] = None
    threshold: Optional[float] = None
    reason: Optional[str] = None
    ms: Optional[float] = None
    #: Where a verifier placed the end of the wake word (remote stages).
    boundary_ms: Optional[int] = None
    detail: dict = field(default_factory=dict)

    @property
    def judged(self) -> bool:
        return self.verdict in JUDGED

    def to_row(self) -> dict:
        row = {"id": self.id, "kind": self.kind, "role": self.role,
               "verdict": self.verdict}
        for key in ("score", "threshold", "reason", "boundary_ms"):
            value = getattr(self, key)
            if value is not None:
                row[key] = value
        if self.ms is not None:
            row["ms"] = round(self.ms, 1)
        if self.detail:
            row["detail"] = self.detail
        return row


def decide(results: list[StageResult], rule: str = RULE_ALL
           ) -> tuple[str, Optional[StageResult]]:
    """The cascade's verdict on finished results, and the stage it went by.

    One refusal among the required stages refuses. Otherwise a required
    stage that accepted accepts. Under ``RULE_ANY`` it is the other way
    round: one acceptance accepts, and only refusals alone refuse. With none of them able to judge, the
    fallback stages decide in their order. With nothing judged at all the
    wake word stands, unverified (None as the deciding stage).
    """
    required = [r for r in results if r.role == ROLE_REQUIRED and r.judged]
    if rule == RULE_ANY:
        for result in required:
            if result.verdict == ACCEPTED:
                return ACCEPTED, result
    for result in required:
        if result.verdict == REJECTED:
            return REJECTED, result
    if required:
        return ACCEPTED, required[0]
    for result in results:
        if result.role == ROLE_FALLBACK and result.judged:
            return result.verdict, result
    return ACCEPTED, None


def decide_early(stages: list[dict], results: dict[str, StageResult],
                 rule: str = RULE_ALL) -> Optional[tuple[str, Optional[StageResult]]]:
    """The verdict as soon as no outstanding stage can change it, else None.

    ``stages`` in their configured order; ``results`` the finished ones.
    """
    deciding = [s for s in stages if s["role"] in (ROLE_REQUIRED, ROLE_FALLBACK)]
    done = [results[s["id"]] for s in deciding if s["id"] in results]
    certain = ACCEPTED if rule == RULE_ANY else REJECTED
    if any(r.role == ROLE_REQUIRED and r.verdict == certain for r in done):
        return decide(done, rule)
    required = [s for s in deciding if s["role"] == ROLE_REQUIRED]
    if any(s["id"] not in results for s in required):
        return None
    if any(results[s["id"]].judged for s in required):
        return decide(done, rule)
    # No required stage could judge: the fallbacks decide, in order — so a
    # later one's answer waits for every earlier one to have finished.
    for stage in deciding:
        if stage["role"] != ROLE_FALLBACK:
            continue
        if stage["id"] not in results:
            return None
        if results[stage["id"]].judged:
            return decide(done, rule)
    return decide(done, rule)


# ---------------------------------------------------------------------------
# vsWakeWord (vs-wake-word-ctc-v1): log-mel front end, CTC phoneme decode
# ---------------------------------------------------------------------------


def _hann(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos((2.0 * math.pi * i) / (n - 1))).astype(np.float32)


def _mel_filterbank(n_mels: int, n_fft: int, sample_rate: int,
                    f_min: float, f_max: float) -> np.ndarray:
    """The filterbank of vsWakeWord's own front end, number for number."""
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min, mel_max = hz_to_mel(f_min), hz_to_mel(f_max)
    hz: list[float] = []
    bins: list[int] = []
    for i in range(n_mels + 2):
        h = mel_to_hz(mel_min + (i / (n_mels + 1)) * (mel_max - mel_min))
        hz.append(h)
        bins.append(max(0, min(n_fft // 2, int(math.floor((n_fft + 1) * h / sample_rate)))))
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, fb.shape[1])):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, fb.shape[1])):
            fb[m - 1, k] = (right - k) / max(1, right - center)
        fb[m - 1] *= 2.0 / max(1e-6, hz[m + 1] - hz[m - 1])
    return fb.astype(np.float32)


def ctc_greedy(logits: np.ndarray, blank_id: int = 1, pad_id: int = 0
               ) -> tuple[list[int], list[float]]:
    """Greedy CTC decode: each run of one symbol becomes the symbol, with the
    mean of its raw logits as its confidence; blanks and padding drop out."""
    best = np.argmax(logits, axis=1)
    values = logits[np.arange(len(best)), best]
    ids: list[int] = []
    confs: list[float] = []
    i, n = 0, len(best)
    while i < n:
        token = int(best[i])
        j, total = i, 0.0
        while j < n and int(best[j]) == token:
            total += float(values[j])
            j += 1
        if token not in (blank_id, pad_id):
            ids.append(token)
            confs.append(total / (j - i))
        i = j
    return ids, confs


def _edit_distance(a: list[int], b: list[int]) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        curr = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len(b)]


def _anchored_distance(hay: list[int], target: list[int], anchors: list[int]) -> int:
    """Edit distance with the anchor phonemes required, in order: "s…t…i"
    must be there for "satori", whatever happens between them."""
    if not anchors:
        return _edit_distance(hay, target)
    positions = []
    search = 0
    for anchor in anchors:
        want = target[anchor]
        found = next((k for k in range(search, len(hay)) if hay[k] == want), -1)
        if found < 0:
            return 999
        positions.append(found)
        search = found + 1
    total, pt, ph = 0, 0, 0
    for anchor, pos in zip(anchors, positions):
        total += _edit_distance(hay[ph:pos], target[pt:anchor])
        pt, ph = anchor + 1, pos + 1
    return total + _edit_distance(hay[ph:], target[pt:])


def ctc_match_confidence(ids: list[int], confs: list[float], target: list[int],
                         anchors: list[int], max_edits: int = 1,
                         trail_tolerance: int = 1) -> float:
    """The best mean confidence over a stretch of the decode that is the
    target (or within ``max_edits`` of it, anchors kept) and ends at most
    ``trail_tolerance`` symbols before the window does; -inf if none is."""
    if not ids:
        return -math.inf
    length = len(target)
    best = -math.inf
    for start in range(0, len(ids) - length + 1):
        if ids[start:start + length] == target:
            trailing = len(ids) - (start + length)
            if trail_tolerance < 0 or trailing <= trail_tolerance:
                best = max(best, sum(confs[start:start + length]) / length)
    if max_edits > 0:
        for win in range(length, min(len(ids), length + max_edits) + 1):
            for start in range(0, len(ids) - win + 1):
                trailing = len(ids) - (start + win)
                if trail_tolerance >= 0 and trailing > trail_tolerance:
                    continue
                if _anchored_distance(ids[start:start + win], target, anchors) <= max_edits:
                    best = max(best, sum(confs[start:start + win]) / win)
    return best


def _fired_before_end(values: np.ndarray, threshold: float) -> Optional[int]:
    """How many ms before the end of the audio a model went off, the way a
    satellite running it would have; None if it did not. Of several times the
    last one, and a dip of less than half a second is not a second time."""
    over = np.flatnonzero(np.asarray(values) >= threshold)
    if not len(over):
        return None
    again = np.flatnonzero(np.diff(over) > 5)
    first = over[again[-1] + 1] if len(again) else over[0]
    return int(len(values) - 1 - first) * (_STEP_SAMPLES * 1000 // _RATE)


def _consecutive_level(values: np.ndarray, frames: int) -> float:
    """The highest threshold at which ``frames`` values in a row clear it."""
    if len(values) < frames or frames < 1:
        return -math.inf
    if frames == 1:
        return float(np.max(values))
    windows = np.lib.stride_tricks.sliding_window_view(values, frames)
    return float(np.max(np.min(windows, axis=1)))


class VsWakeWordModel:
    """A ``vs-wake-word-ctc-v1`` model: frame-wise phoneme logits over a
    1.3 s window, matched against the wake word's phonemes."""

    kind = MODEL_VSWW

    def __init__(self, manifest: dict, session) -> None:
        if manifest.get("format") != VSWW_FORMAT:
            raise ValueError(f"not a {VSWW_FORMAT} manifest")
        fc = manifest.get("feature_config") or {}
        if int(fc.get("sample_rate", _RATE)) != _RATE:
            raise ValueError("only 16 kHz vsWakeWord models are supported")
        if fc.get("window_cmn"):
            raise ValueError("vsWakeWord models with window_cmn are not supported yet")
        self.manifest = manifest
        self.frames = int(fc.get("frames", 128))
        self.frame_len = int(fc.get("frame_samples", 400))
        self.hop = int(fc.get("hop_samples", 160))
        self.n_fft = int(fc.get("n_fft", 512))
        self.floor = float(fc.get("log_floor", 1e-6))
        self.window = _hann(self.frame_len)
        self.fb = _mel_filterbank(int(fc.get("n_mels", 40)), self.n_fft, _RATE,
                                  float(fc.get("f_min", 80.0)), float(fc.get("f_max", 7600.0)))
        #: One window per 80 ms, as the satellite runs it.
        self.step = max(1, 1280 // self.hop)
        ctc = manifest.get("ctc") or {}
        self.blank_id = int(ctc.get("blank_id", 1))
        self.pad_id = int(ctc.get("pad_id", 0))
        targets = ctc.get("wake_word_targets") or []
        if not targets or not all(targets):
            raise ValueError("the manifest names no wake word phonemes (ctc.wake_word_targets)")
        self.targets = [[int(x) for x in t] for t in targets]
        n = len(self.targets)

        def per_target(key: str, fallback):
            values = ctc.get(key)
            return list(values) if isinstance(values, list) and len(values) == n else [fallback] * n

        self.max_edits = [int(v) for v in per_target("target_max_edit_distance",
                                                     ctc.get("max_edit_distance", 1))]
        self.min_conf = [float(v) for v in per_target("target_min_matched_confidence",
                                                      ctc.get("min_matched_confidence", 8.0))]
        anchors = ctc.get("wake_word_target_anchors")
        self.anchors = ([list(a) for a in anchors] if isinstance(anchors, list)
                        and len(anchors) == n else [[]] * n)
        self.trail = int(ctc.get("wake_word_trail_tolerance", 1))
        runtime = manifest.get("runtime") or {}
        hits = runtime.get("target_required_hits")
        self.required_hits = ([int(h) for h in hits] if isinstance(hits, list) and len(hits) == n
                              else [int(runtime.get("required_hits", 1))] * n)
        bypass = runtime.get("high_confidence_bypass")
        self.bypass = float(bypass) if bypass is not None else math.inf
        self.bypass_hits = int(runtime.get("high_confidence_bypass_min_hits", 1))
        self.phonemes = ctc.get("wake_word_target_phonemes") or []
        self.session = session
        inputs = session.get_inputs()
        self.input_name = inputs[0].name
        shape = list(inputs[0].shape)
        if len(shape) != 3 or shape[1] not in (self.frames, None) and isinstance(shape[1], int):
            raise ValueError(f"model input {shape} does not fit the manifest's "
                             f"{self.frames} frames")

    @property
    def default_threshold(self) -> float:
        return self.min_conf[0]

    @property
    def default_frames(self) -> int:
        return self.required_hits[0]

    def _log_mel(self, audio: np.ndarray) -> np.ndarray:
        n = len(audio)
        if n < self.frame_len:
            audio = np.pad(audio, (0, self.frame_len - n))
            n = self.frame_len
        count = 1 + (n - self.frame_len) // self.hop
        index = np.arange(self.frame_len)[None, :] + self.hop * np.arange(count)[:, None]
        frames = audio[index] * self.window[None, :]
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        return np.log(np.maximum(power @ self.fb.T, self.floor)).astype(np.float32)

    def confidences(self, samples: np.ndarray) -> np.ndarray:
        """Per 80 ms window (the last one ending with the audio), per target:
        the match confidence, -inf where the window holds no match."""
        window = (self.frames - 1) * self.hop + self.frame_len
        samples = pad_front(samples, window + (_MIN_POSITIONS - 1) * self.step * self.hop)
        audio = samples.astype(np.float32) / 32768.0
        mel = self._log_mel(audio)
        if len(mel) < self.frames:
            mel = np.pad(mel, ((self.frames - len(mel), 0), (0, 0)), mode="edge")
        starts = list(range(len(mel) - self.frames, -1, -self.step))[::-1]
        out = np.full((len(starts), len(self.targets)), -math.inf, dtype=np.float64)
        for row, start in enumerate(starts):
            window = mel[start:start + self.frames][None, :, :].astype(np.float32)
            logits = self.session.run(None, {self.input_name: window})[0][0]
            ids, confs = ctc_greedy(np.asarray(logits), self.blank_id, self.pad_id)
            for t, target in enumerate(self.targets):
                out[row, t] = ctc_match_confidence(ids, confs, target, self.anchors[t],
                                                   self.max_edits[t], self.trail)
        return out

    def score(self, samples: np.ndarray, threshold: Optional[float] = None,
              frames: Optional[int] = None) -> ModelScore:
        confs = self.confidences(samples)
        best: Optional[ModelScore] = None
        for t in range(len(self.targets)):
            c = confs[:, t]
            thr = float(threshold) if threshold is not None else self.min_conf[t]
            hits = int(frames) if frames else self.required_hits[t]
            bypass = max(self.bypass, thr)
            fired, streak = False, 0
            for value in c:
                streak = streak + 1 if value >= thr else 0
                if streak >= hits or (value >= bypass and streak >= self.bypass_hits):
                    fired = True
            level = _consecutive_level(c, hits)
            candidate = ModelScore(
                accepted=fired, score=_finite(level),
                peak=_finite(float(np.max(c)) if len(c) else -math.inf),
                threshold=thr, frames=hits,
                detail={"windows": len(c), "before_end_ms": _fired_before_end(c, thr)},
            )
            if best is None or (candidate.accepted, candidate.score or -1e9) > (
                    best.accepted, best.score or -1e9):
                best = candidate
        assert best is not None
        return best


# ---------------------------------------------------------------------------
# openWakeWord: shared mel + embedding front end, a classifier on top
# ---------------------------------------------------------------------------


class OwwFrontend:
    """openWakeWord's melspectrogram and speech embedding models."""

    def __init__(self, melspec, embedding) -> None:
        self.melspec = melspec
        self.embedding = embedding
        self._mel_input = melspec.get_inputs()[0].name
        self._emb_input = embedding.get_inputs()[0].name

    def embeddings(self, samples: np.ndarray) -> np.ndarray:
        """(n, 96) embeddings, one per 80 ms, from int16-valued samples —
        the same windows openWakeWord feeds its classifiers when streaming."""
        x = samples.astype(np.float32)[None, :]
        spec = np.squeeze(self.melspec.run(None, {self._mel_input: x})[0])
        spec = spec / 10.0 + 2.0
        if spec.ndim == 1:
            spec = spec[None, :]
        count = (len(spec) - _OWW_MEL_WINDOW) // _OWW_MEL_STEP + 1
        if count <= 0:
            return np.zeros((0, 96), dtype=np.float32)
        windows = np.stack([spec[i * _OWW_MEL_STEP:i * _OWW_MEL_STEP + _OWW_MEL_WINDOW]
                            for i in range(count)])[..., None].astype(np.float32)
        out = self.embedding.run(None, {self._emb_input: windows})[0]
        return np.asarray(out, dtype=np.float32).reshape(count, -1)


class OpenWakeWordModel:
    """An openWakeWord classifier: 16 embeddings (2 s) in, one score out."""

    kind = MODEL_OWW
    default_threshold = 0.5
    default_frames = 1

    def __init__(self, session, frontend: Optional[OwwFrontend]) -> None:
        inputs = session.get_inputs()
        shape = list(inputs[0].shape)
        if len(shape) != 3 or shape[1:] != [_OWW_EMBEDDINGS, 96]:
            raise ValueError(f"not an openWakeWord classifier (input {shape}, "
                             f"expected [batch, {_OWW_EMBEDDINGS}, 96])")
        self.session = session
        self.input_name = inputs[0].name
        self.frontend = frontend

    def score(self, samples: np.ndarray, threshold: Optional[float] = None,
              frames: Optional[int] = None) -> ModelScore:
        if self.frontend is None:
            raise RuntimeError("openWakeWord front end missing")
        audio = pad_front(samples, _OWW_WINDOW_SAMPLES + (_MIN_POSITIONS - 1) * _STEP_SAMPLES
                          ).astype(np.float32)
        emb = self.frontend.embeddings(audio)
        if len(emb) < _OWW_EMBEDDINGS:
            emb = np.concatenate([np.zeros((_OWW_EMBEDDINGS - len(emb), emb.shape[1] or 96),
                                           dtype=np.float32), emb])
        windows = np.lib.stride_tricks.sliding_window_view(emb, _OWW_EMBEDDINGS, axis=0)
        windows = np.ascontiguousarray(np.transpose(windows, (0, 2, 1)), dtype=np.float32)
        scores = np.asarray(self.session.run(None, {self.input_name: windows})[0],
                            dtype=np.float64).reshape(-1)
        thr = float(threshold) if threshold is not None else self.default_threshold
        hits = int(frames) if frames else self.default_frames
        level = _consecutive_level(scores, hits)
        return ModelScore(accepted=level >= thr, score=_finite(level),
                          peak=_finite(float(np.max(scores))), threshold=thr,
                          frames=hits, detail={
                              "windows": len(scores),
                              "before_end_ms": _fired_before_end(scores, thr)})


def analysis_window(pcm: bytes, wake_word_audio_ms: int,
                    tail_ms: int = DEFAULT_TAIL_MS,
                    search_ms: int = SEARCH_MS) -> np.ndarray:
    """The samples a model judges: up to ``search_ms`` before the detection
    and ``tail_ms`` after it."""
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")
    end = min(len(samples), (wake_word_audio_ms + tail_ms) * _RATE // 1000)
    start = max(0, wake_word_audio_ms * _RATE // 1000 - search_ms * _RATE // 1000)
    return samples[start:end]


# ---------------------------------------------------------------------------
# Uploaded models on disk
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "model"


class ModelStore:
    """Uploaded wake word models under ``<data_dir>/wake_models/<id>/``:
    ``model.onnx``, a vsWakeWord ``manifest.json``, and ``meta.json``."""

    def __init__(self, root: Optional[Path], *,
                 session_factory: Callable[[bytes], Any] = _onnx_session,
                 fetch: Optional[Callable[[str], Awaitable[bytes]]] = None) -> None:
        self.root = Path(root) if root else None
        self._session = session_factory
        self._fetch = fetch or _fetch_http
        self.meta: dict[str, dict] = {}
        self.loaded: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.frontend: Optional[OwwFrontend] = None
        self.frontend_error: Optional[str] = None
        self.load_all()

    @property
    def _frontend_dir(self) -> Optional[Path]:
        return self.root / "_openwakeword" if self.root else None

    # -- loading -----------------------------------------------------------
    def load_all(self) -> None:
        if self.root is None or not self.root.exists():
            return
        self._load_frontend_from_disk()
        for meta_path in sorted(self.root.glob("*/meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.meta[meta["id"]] = meta
            except (OSError, ValueError, KeyError) as exc:
                _LOGGER.warning("Unreadable wake model %s: %s", meta_path.parent.name, exc)
                continue
            self._load(meta["id"])

    def _load(self, model_id: str) -> None:
        meta = self.meta[model_id]
        folder = self.root / model_id
        try:
            session = self._session((folder / "model.onnx").read_bytes())
            if meta["kind"] == MODEL_VSWW:
                manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                self.loaded[model_id] = VsWakeWordModel(manifest, session)
            elif meta["kind"] == MODEL_OWW:
                self.loaded[model_id] = OpenWakeWordModel(session, self.frontend)
                if self.frontend is None:
                    self.errors[model_id] = "openWakeWord front end not downloaded yet"
                    return
            else:
                raise ValueError(f"unknown model kind {meta['kind']!r}")
            self.errors.pop(model_id, None)
        except Exception as exc:  # a broken file must not stop the rest
            self.loaded.pop(model_id, None)
            self.errors[model_id] = str(exc) or type(exc).__name__
            _LOGGER.warning("Wake model %s not loaded: %s", model_id, self.errors[model_id])

    def _load_frontend_from_disk(self) -> bool:
        folder = self._frontend_dir
        if folder is None:
            return False
        paths = {name: folder / name for name in OWW_FRONTEND}
        if not all(p.exists() for p in paths.values()):
            return False
        try:
            for name, path in paths.items():
                if _sha256(path.read_bytes()) != OWW_FRONTEND[name][1]:
                    raise ValueError(f"{name} does not match openWakeWord v0.5.1")
            self.frontend = OwwFrontend(
                self._session(paths["melspectrogram.onnx"].read_bytes()),
                self._session(paths["embedding_model.onnx"].read_bytes()),
            )
            self.frontend_error = None
        except Exception as exc:
            self.frontend = None
            self.frontend_error = str(exc) or type(exc).__name__
            return False
        for model_id, model in self.loaded.items():
            if isinstance(model, OpenWakeWordModel):
                model.frontend = self.frontend
                self.errors.pop(model_id, None)
        return True

    def needs_frontend(self) -> bool:
        return self.frontend is None and any(
            m.get("kind") == MODEL_OWW for m in self.meta.values())

    async def ensure_frontend(self) -> Optional[str]:
        """Fetch openWakeWord's front end once, if missing. The error, or None."""
        if self.frontend is not None:
            return None
        folder = self._frontend_dir
        if folder is None:
            return "no data directory"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for name, (url, digest) in OWW_FRONTEND.items():
                path = folder / name
                if path.exists() and _sha256(path.read_bytes()) == digest:
                    continue
                data = await self._fetch(url)
                if _sha256(data) != digest:
                    raise ValueError(f"{name} from {url} does not match its checksum")
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
        except Exception as exc:
            self.frontend_error = f"could not fetch openWakeWord's front end: {exc}"
            _LOGGER.warning("%s", self.frontend_error)
            return self.frontend_error
        if not self._load_frontend_from_disk():
            return self.frontend_error or "openWakeWord front end did not load"
        return None

    # -- the API's side --------------------------------------------------------
    def get(self, model_id: Optional[str]):
        return self.loaded.get(model_id or "") if model_id not in self.errors else None

    def describe(self, model_id: str) -> dict:
        meta = dict(self.meta.get(model_id) or {"id": model_id})
        meta["loaded"] = self.get(model_id) is not None
        meta["error"] = self.errors.get(model_id) if model_id in self.meta else "no such model"
        return meta

    def list(self) -> list[dict]:
        return [self.describe(model_id) for model_id in sorted(self.meta)]

    async def add(self, files: list[tuple[str, bytes]], *, name: Optional[str] = None,
                  wake_word: Optional[str] = None) -> dict:
        """Check, store and load an upload; returns its description.

        An openWakeWord classifier is one ``.onnx``; a vsWakeWord model is
        its ``.onnx`` and ``.json`` together. openWakeWord's own two front
        end files are taken too, for an install that cannot fetch them.
        """
        if self.root is None:
            raise ValueError("no data directory")
        files = [(Path(fn or "").name, data) for fn, data in files if data]
        if not files:
            raise ValueError("no file uploaded")
        if sum(len(d) for _, d in files) > MAX_UPLOAD_BYTES:
            raise ValueError("upload too large")
        lower = [(fn.lower(), data) for fn, data in files]
        if any(fn.endswith(".tflite") for fn, _ in lower):
            raise ValueError("microWakeWord models (.tflite) cannot be checked here yet — "
                             "upload the openWakeWord (.onnx) or vsWakeWord (.onnx + .json) "
                             "version of the wake word")
        onnx = [(fn, data) for fn, data in files if fn.lower().endswith(".onnx")]
        manifest = None
        for fn, data in files:
            if fn.lower().endswith(".json"):
                try:
                    parsed = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise ValueError(f"{fn} is not JSON") from exc
                if isinstance(parsed, dict) and str(parsed.get("format", "")).startswith(
                        "vs-wake-word"):
                    manifest = parsed
                elif isinstance(parsed, dict) and ("micro" in parsed or parsed.get("model", "")
                                                   .endswith(".tflite")):
                    raise ValueError("microWakeWord models (.tflite + .json) cannot be "
                                     "checked here yet — upload the openWakeWord (.onnx) or "
                                     "vsWakeWord (.onnx + .json) version")
        if len(onnx) != 1:
            raise ValueError("upload one model: an openWakeWord .onnx, or a vsWakeWord "
                             ".onnx together with its .json")
        filename, data = onnx[0]
        digest = _sha256(data)
        for front_name, (_url, front_digest) in OWW_FRONTEND.items():
            if digest == front_digest:
                folder = self._frontend_dir
                folder.mkdir(parents=True, exist_ok=True)
                (folder / front_name).write_bytes(data)
                self._load_frontend_from_disk()
                return {"frontend": front_name, "ready": self.frontend is not None}
        try:
            session = self._session(data)
        except Exception as exc:
            raise ValueError(f"{filename} is not a readable ONNX model: {exc}") from exc

        suggested = Path(filename).stem
        if manifest is not None:
            if manifest.get("format") != VSWW_FORMAT:
                raise ValueError(f"vsWakeWord format {manifest.get('format')!r} is not "
                                 f"supported (only {VSWW_FORMAT})")
            model = VsWakeWordModel(manifest, session)
            model.score(np.zeros(_RATE, dtype=np.int16))  # it runs at all
            kind = MODEL_VSWW
            suggested = str(manifest.get("name") or suggested)
            defaults = {"threshold": model.default_threshold, "frames": model.default_frames,
                        "phonemes": model.phonemes}
        else:
            model = OpenWakeWordModel(session, self.frontend)
            kind = MODEL_OWW
            defaults = {"threshold": model.default_threshold, "frames": model.default_frames}
            # "satori_production.onnx" is a model of "satori".
            suggested = suggested.split("_")[0] if "_" in suggested else suggested

        word = normalize_wake_word(wake_word or suggested)
        if not word:
            raise ValueError("which wake word is this model for?")
        model_id = f"{_slug(word)}-{kind}-{digest[:8]}"
        folder = self.root / model_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.onnx").write_bytes(data)
        if manifest is not None:
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        meta = {
            "id": model_id, "name": (name or Path(filename).stem)[:80], "kind": kind,
            "wake_word": word, "file": filename, "size": len(data), "sha256": digest,
            "uploaded_at": datetime.now().isoformat(timespec="seconds"), **defaults,
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self.meta[model_id] = meta
        self._load(model_id)
        if kind == MODEL_OWW and self.frontend is None:
            await self.ensure_frontend()
        return self.describe(model_id)

    def remove(self, model_id: str) -> bool:
        if model_id not in self.meta or self.root is None:
            return False
        folder = self.root / model_id
        for path in folder.glob("*"):
            path.unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass
        self.meta.pop(model_id, None)
        self.loaded.pop(model_id, None)
        self.errors.pop(model_id, None)
        return True


async def _fetch_http(url: str) -> bytes:
    import httpx

    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content


# ---------------------------------------------------------------------------
# The configured cascades
# ---------------------------------------------------------------------------


def stage_id(stage: dict) -> str:
    if stage["kind"] == KIND_MODEL:
        return f"model:{stage['model']}"
    if stage["kind"] == KIND_REMOTE:
        return f"remote:{stage['source']}"
    return "voice"


def clean_word_config(word: str, data: dict, *, sources: tuple[str, ...]) -> dict:
    """A wake word's cascade as given by the API, checked and normalised."""
    word = normalize_wake_word(word)
    if not word:
        raise ValueError("a wake word needs an id")
    if not isinstance(data, dict):
        raise ValueError("a cascade is an object")
    stages: list[dict] = []
    seen: set[str] = set()
    for raw in data.get("stages") or []:
        if not isinstance(raw, dict):
            raise ValueError("a stage is an object")
        kind, role = raw.get("kind"), raw.get("role", ROLE_REQUIRED)
        if kind not in KINDS:
            raise ValueError(f"stage kind must be one of {', '.join(KINDS)}")
        if role not in ROLES:
            raise ValueError(f"stage role must be one of {', '.join(ROLES)}")
        stage: dict[str, Any] = {"kind": kind, "role": role}
        if kind == KIND_MODEL:
            if not raw.get("model"):
                raise ValueError("a model stage names its model")
            stage["model"] = str(raw["model"])
            if raw.get("threshold") is not None:
                stage["threshold"] = float(raw["threshold"])
            if raw.get("frames") is not None:
                frames = int(raw["frames"])
                if not 1 <= frames <= 10:
                    raise ValueError("frames must be between 1 and 10")
                stage["frames"] = frames
        elif kind == KIND_REMOTE:
            if raw.get("source") not in sources:
                raise ValueError(f"a remote stage's source must be one of {', '.join(sources)}")
            stage["source"] = raw["source"]
        stage["id"] = stage_id(stage)
        if stage["id"] in seen:
            raise ValueError(f"{stage['id']} is listed twice")
        seen.add(stage["id"])
        stages.append(stage)
    if len(stages) > _MAX_STAGES:
        raise ValueError(f"at most {_MAX_STAGES} stages")
    tail = int(data.get("tail_ms", DEFAULT_TAIL_MS))
    rule = data.get("rule") or RULE_ALL
    if rule not in RULES:
        raise ValueError(f"rule must be one of {', '.join(RULES)}")
    return {
        "id": word,
        "phrase": str(data.get("phrase") or word.replace("_", " ")).strip()[:60],
        "enabled": bool(data.get("enabled", True)),
        "tail_ms": max(0, min(MAX_TAIL_MS, tail)),
        "rule": rule,
        # Listed even when no stage can check it: accepted unchecked, its
        # audio kept (see ``WakeProxy.collects``).
        "collect": bool(data.get("collect", False)),
        "stages": stages,
    }


class CascadeConfig:
    """The wake words given a cascade by hand, kept in ``cascade.json``.
    A wake word not listed here gets one made up from the verifiers
    (see ``WakeProxy.auto_config``)."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.words: dict[str, dict] = {}
        if path is not None and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.words = {normalize_wake_word(k): v
                              for k, v in (data.get("words") or {}).items()}
            except (OSError, ValueError, AttributeError) as exc:
                _LOGGER.warning("Unreadable %s: %s", path, exc)

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"words": self.words}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            _LOGGER.warning("Could not save the wake word cascades: %s", exc)

    def set(self, word: str, data: dict, *, sources: tuple[str, ...]) -> dict:
        config = clean_word_config(word, data, sources=sources)
        self.words[config["id"]] = config
        self.save()
        return config

    def remove(self, word: str) -> bool:
        removed = self.words.pop(normalize_wake_word(word), None) is not None
        if removed:
            self.save()
        return removed


__all__ = [
    "ACCEPTED",
    "CascadeConfig",
    "ERROR",
    "KINDS",
    "ModelScore",
    "ModelStore",
    "OpenWakeWordModel",
    "OwwFrontend",
    "REJECTED",
    "ROLES",
    "RULES",
    "RULE_ALL",
    "RULE_ANY",
    "SKIPPED",
    "StageResult",
    "TIMEOUT",
    "VsWakeWordModel",
    "analysis_window",
    "ctc_greedy",
    "ctc_match_confidence",
    "decide",
    "decide_early",
    "normalize_wake_word",
]
