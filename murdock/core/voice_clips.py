"""Voice samples from somebody talking: cutting, and checking it is one voice.

A person answers a few questions at a satellite (``wyoming_murdock.
voice_training``). What was recorded is cut into clips of a few seconds at
the pauses, and each clip is held against the rest: whoever talked most is
the person being learnt, and a clip that sounds like somebody else (the
host helping, a television) is put aside. Nothing is decided here for good:
a person listens and chooses.

The numbers were measured on 53 recordings of five people (2026-12-26, CAM++
cosine distance). Clips cut from one recording, so one microphone and one
minute as here, were 0.11 to 0.36 apart; clips of two people 0.45 and more
(5th percentile). At ``OTHER_VOICE`` nine own clips in ten are kept. Clips of
1.5 s vary too much to tell voices apart, hence no shorter ones. How long the
clips are hardly matters to the profile they make, but how much speech there
is does: 6 s, 12 s and 24 s left two seconds of the same voice at 0.54, 0.47
and 0.42, and 36 s no nearer than 24 s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

RATE = 16000
_BYTES_PER_SECOND = RATE * 2

CLIP_SECONDS = 4.0
"""Speech in a clip before it may end, at the next pause."""
MAX_CLIP_SECONDS = 7.0
"""Speech in a clip at most: without a pause it is cut here."""
MIN_CLIP_SECONDS = 2.0
"""Less speech than this is no sample: too short to tell voices apart."""

_BLIP_SECONDS = 0.1
_JOIN_SECONDS = 0.2
"""Speech this close together is one stretch, not two with a pause."""
_PAUSE_SECONDS = 0.3
"""How much of a pause inside a clip stays."""
_EDGE_SECONDS = 0.15

OTHER_VOICE = 0.40
"""A clip this far from the rest is somebody else, or too unclear to use."""
OTHER_HALF = 0.50
"""The same for half a clip: shorter, so it varies more."""
MIN_HALF_SECONDS = 1.9
KNOWN_VOICE = 0.38
"""A clip this near to another enrolled person's profile..."""
KNOWN_MARGIN = 0.05
"""...and nearer by this much than to the rest of the clips is theirs."""
SAME_PERSON = 0.35
"""The whole of it this near to an enrolled person's profile: it is them."""
NOT_THE_PERSON = 0.60
"""The whole of it this far from the profile it is meant for: it is not."""

WHY_OTHER = "other_voice"
WHY_KNOWN = "known_voice"
WHY_MIXED = "two_voices"


def speech_seconds(pcm: bytes) -> float:
    return len(pcm) / _BYTES_PER_SECOND


def _slice(pcm: bytes, start: float, end: float) -> bytes:
    a = max(0, int(start * RATE)) * 2
    b = min(len(pcm) // 2, int(end * RATE)) * 2
    return pcm[a:max(a, b)]


def _stretches(segments: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The speech, short gaps closed, blips dropped, and nothing longer than
    a clip may be."""
    joined: list[list[float]] = []
    for start, end in segments:
        if joined and start - joined[-1][1] <= _JOIN_SECONDS:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    out = []
    for start, end in joined:
        length = end - start
        if length < _BLIP_SECONDS:
            continue
        parts = max(1, int(np.ceil(length / MAX_CLIP_SECONDS - 1e-9)))
        out += [(start + length * i / parts, start + length * (i + 1) / parts)
                for i in range(parts)]
    return out


def cut(pcm: bytes, segments: Sequence[tuple[float, float]]) -> list[tuple[bytes, float]]:
    """One recording (16 kHz mono PCM) as clips, each with the seconds of
    speech in it. ``segments``: where speech is, in seconds.

    Clips end at pauses. Long pauses inside one are shortened, so it is
    mostly speech, and a rest too short to stand alone joins the clip
    before it."""
    groups: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def spoken(group) -> float:
        return sum(end - start for start, end in group)

    for stretch in _stretches(segments):
        length = stretch[1] - stretch[0]
        if current and (spoken(current) >= CLIP_SECONDS - 1e-9
                        or spoken(current) + length > MAX_CLIP_SECONDS + 1e-9):
            groups.append(current)
            current = []
        current.append(stretch)
    if current:
        groups.append(current)
    if len(groups) > 1 and spoken(groups[-1]) < MIN_CLIP_SECONDS:
        rest = groups.pop()
        groups[-1] += rest

    clips = []
    for group in groups:
        seconds = spoken(group)
        if seconds < MIN_CLIP_SECONDS:
            continue
        audio = bytearray()
        for i, (start, end) in enumerate(group):
            before = _EDGE_SECONDS if i == 0 else min(
                _PAUSE_SECONDS / 2, (start - group[i - 1][1]) / 2)
            after = _EDGE_SECONDS if i == len(group) - 1 else min(
                _PAUSE_SECONDS / 2, (group[i + 1][0] - end) / 2)
            audio += _slice(pcm, start - max(0.0, before), end + max(0.0, after))
        clips.append((bytes(audio), seconds))
    return clips


def halves(pcm: bytes) -> list[bytes]:
    """Both halves of a clip, or none when they are too short to judge."""
    middle = len(pcm) // 4 * 2
    if speech_seconds(pcm[:middle]) < MIN_HALF_SECONDS:
        return []
    return [pcm[:middle], pcm[middle:]]


@dataclass
class ClipVoice:
    """What the speaker model makes of a clip."""

    embedding: np.ndarray
    seconds: float
    halves: Sequence[np.ndarray] = ()


@dataclass
class Verdict:
    ok: bool = True
    why: Optional[str] = None
    """``WHY_OTHER``, ``WHY_KNOWN`` or ``WHY_MIXED``."""
    sounds_like: Optional[str] = None
    """The enrolled person it sounds like, for ``WHY_KNOWN``."""
    distance: Optional[float] = None
    """To the rest of the clips; None when there is no rest."""


@dataclass
class Judgement:
    clips: list[Verdict] = field(default_factory=list)
    sounds_like: Optional[str] = None
    """Somebody else enrolled whom the whole of it sounds like."""
    unlike_profile: bool = False
    """The person has a profile already, and this does not sound like it."""


def _unit(vector) -> Optional[np.ndarray]:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else None


def _mean(vectors: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    return _unit(np.mean(vectors, axis=0)) if len(vectors) else None


def _distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    return 1.0 - float(a @ b) if a is not None and b is not None else 2.0


def _to_profile(vector: Optional[np.ndarray], profile: dict) -> float:
    """The nearer of a person's profile and theirs for this microphone."""
    return min(_distance(vector, _unit(p))
               for p in (profile["centroid"], profile.get("satellite")) if p is not None)


def judge(clips: Sequence[ClipVoice], known: Sequence[dict] = (),
          person: Optional[str] = None) -> Judgement:
    """Which clips are the voice that talked most.

    ``known``: the enrolled people (``SpeakerStore.voiceprints``);
    ``person``: whose voice is being learnt, who may be one of them."""
    if not clips:
        return Judgement()
    units = [_unit(c.embedding) for c in clips]
    seconds = np.asarray([c.seconds for c in clips])

    # Whoever talked most: the clip with the most speech close to it, then
    # everything near the middle of that, until it no longer changes.
    near = [[_distance(a, b) <= OTHER_VOICE for b in units] for a in units]
    first = int(np.argmax([seconds[row].sum() for row in near]))
    members = {i for i, close in enumerate(near[first]) if close} | {first}

    def rest(i: int) -> Optional[np.ndarray]:
        return _mean([units[j] for j in sorted(members - {i}) if units[j] is not None])

    for _ in range(5):
        now = {i for i in range(len(clips))
               if _distance(units[i], rest(i)) <= OTHER_VOICE} or {first}
        if now == members:
            break
        members = now

    own = _mean([units[i] for i in sorted(members) if units[i] is not None])
    others = [k for k in known if k["name"] != person]
    result = Judgement()
    nearest = min(others, key=lambda k: _to_profile(own, k), default=None)
    if nearest is not None and _to_profile(own, nearest) <= SAME_PERSON:
        result.sounds_like = nearest["name"]
    mine = next((k for k in known if k["name"] == person), None)
    if mine is not None:
        result.unlike_profile = _to_profile(own, mine) > NOT_THE_PERSON

    for i, clip in enumerate(clips):
        alone = not (members - {i})
        distance = None if alone else _distance(units[i], rest(i))
        verdict = Verdict(distance=distance)
        theirs = min(((_to_profile(units[i], k), k["name"]) for k in others),
                     default=(2.0, None))
        if result.sounds_like is None and theirs[0] <= KNOWN_VOICE and (
                distance is None or theirs[0] + KNOWN_MARGIN <= distance):
            verdict.ok, verdict.why, verdict.sounds_like = False, WHY_KNOWN, theirs[1]
        elif i not in members:
            verdict.ok, verdict.why = False, WHY_OTHER
        elif not alone and any(_distance(_unit(h), rest(i)) > OTHER_HALF for h in clip.halves):
            verdict.ok, verdict.why = False, WHY_MIXED
        result.clips.append(verdict)
    return result


__all__ = ["CLIP_SECONDS", "ClipVoice", "Judgement", "MAX_CLIP_SECONDS", "MIN_CLIP_SECONDS",
           "Verdict", "WHY_KNOWN", "WHY_MIXED", "WHY_OTHER", "cut", "halves", "judge",
           "speech_seconds"]
