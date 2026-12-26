"""Cutting answers into voice samples, and telling whose voice they are."""

from __future__ import annotations

import numpy as np
import pytest

from murdock.core import voice_clips as vc
from murdock.core.voice_clips import ClipVoice, cut, halves, judge


def _pcm(seconds: float) -> bytes:
    """Every sample its own number, to see which ones a clip holds."""
    return np.arange(int(seconds * 16000), dtype=np.int64).astype(np.int16).tobytes()


def _length(pcm: bytes) -> float:
    return len(pcm) / 32000


def test_clips_end_at_pauses_and_hold_a_few_seconds_of_speech():
    clips = cut(_pcm(20), [(1.0, 3.0), (3.5, 5.7), (7.0, 9.5), (9.9, 12.0)])
    assert [round(s, 1) for _, s in clips] == [4.2, 4.6]
    first, second = (np.frombuffer(p, np.int16) for p, _ in clips)
    # A little before the first word and after the last, the pause between.
    assert first[0] == np.int16(int(0.85 * 16000))
    assert _length(clips[0][0]) == pytest.approx(4.2 + 0.3 + 0.3, abs=0.01)
    assert len(second) > 4.6 * 16000


def test_a_long_pause_inside_a_clip_is_shortened():
    [(pcm, seconds)] = cut(_pcm(20), [(1.0, 3.0), (6.0, 8.0)])
    assert seconds == pytest.approx(4.0)
    assert _length(pcm) == pytest.approx(4.0 + 0.3 + 0.3, abs=0.01)


def test_speech_without_a_pause_is_cut_all_the_same():
    clips = cut(_pcm(20), [(0.5, 18.5)])
    assert [round(s, 1) for _, s in clips] == [6.0, 6.0, 6.0]
    assert sum(_length(p) for p, _ in clips) == pytest.approx(18.0 + 6 * 0.15, abs=0.05)


@pytest.mark.parametrize("last, clips", [
    (1.0, [5.5]),           # too short to stand alone: joins the one before
    (2.5, [4.5, 2.5]),
])
def test_a_short_rest_joins_the_clip_before_it(last, clips):
    found = cut(_pcm(20), [(1.0, 5.5), (6.5, 6.5 + last)])
    assert [round(s, 1) for _, s in found] == clips


def test_too_little_speech_is_no_sample():
    assert cut(_pcm(10), [(1.0, 1.9)]) == []
    assert cut(_pcm(10), []) == []
    # Clicks are not speech, however many there are.
    assert cut(_pcm(20), [(i, i + 0.06) for i in range(1, 18)]) == []


def test_halves_are_only_judged_when_long_enough():
    assert halves(_pcm(3.0)) == []
    a, b = halves(_pcm(5.0))
    assert len(a) % 2 == 0 and a + b == _pcm(5.0)


# --- whose voice -------------------------------------------------------------------


def _voice(*direction) -> np.ndarray:
    v = np.zeros(8)
    v[:len(direction)] = direction
    return v / np.linalg.norm(v)


ANNA, BEN = _voice(1), _voice(0, 1)
#: Anna as clips really are: a little different each time.
ANNAS = [_voice(1, 0, 0.3), _voice(1, 0, -0.3), _voice(1, 0, 0, 0.3), _voice(1, 0, 0, -0.3)]


def _profile(name, centroid, satellite=None):
    return {"id": 1, "name": name, "centroid": centroid, "satellite": satellite}


def _judge(vectors, known=(), person="Anna", seconds=4.0, halves=None):
    clips = [ClipVoice(v, seconds, (halves or {}).get(i, ())) for i, v in enumerate(vectors)]
    return judge(clips, known, person)


def test_one_voice_is_kept_whole():
    found = _judge(ANNAS)
    assert [c.ok for c in found.clips] == [True] * 4
    assert all(c.distance < 0.2 for c in found.clips)
    assert found.sounds_like is None and not found.unlike_profile


def test_whoever_talked_less_is_put_aside():
    found = _judge([ANNAS[0], BEN, *ANNAS[1:], BEN])
    assert [c.ok for c in found.clips] == [True, False, True, True, True, False]
    assert found.clips[1].why == vc.WHY_OTHER and found.clips[1].sounds_like is None


def test_the_most_speech_counts_not_the_most_clips():
    clips = [ClipVoice(a, 7.0) for a in ANNAS[:2]] + [ClipVoice(BEN, 2.0) for _ in range(3)]
    assert [c.ok for c in judge(clips).clips] == [True, True, False, False, False]


def test_a_clip_of_somebody_enrolled_says_who():
    found = _judge([*ANNAS, BEN], [_profile("Ben", BEN)])
    assert found.clips[-1].why == vc.WHY_KNOWN and found.clips[-1].sounds_like == "Ben"
    assert found.sounds_like is None


def test_the_nearer_profile_of_that_microphone_counts():
    far = _voice(0, 1, 0, 0, 2)
    assert _judge([*ANNAS, BEN], [_profile("Ben", far)]).clips[-1].why == vc.WHY_OTHER
    assert _judge([*ANNAS, BEN], [_profile("Ben", far, BEN)]).clips[-1].sounds_like == "Ben"


def test_two_voices_in_one_clip_are_noticed():
    both = _voice(1, 0.45)
    found = _judge([*ANNAS, both], halves={4: (ANNA, BEN), 0: (ANNA, ANNA)})
    assert found.clips[4].why == vc.WHY_MIXED and found.clips[0].ok


def test_a_voice_already_known_under_another_name_is_said_once():
    """The clips are one voice, so they stay chosen; it is the name that is
    in doubt."""
    found = _judge(ANNAS, [_profile("Mia", ANNA)])
    assert found.sounds_like == "Mia" and all(c.ok for c in found.clips)


def test_a_voice_unlike_the_persons_own_profile_is_said():
    assert _judge(ANNAS, [_profile("Anna", BEN)]).unlike_profile
    near = _judge(ANNAS, [_profile("Anna", ANNA)])
    assert not near.unlike_profile and near.sounds_like is None


def test_a_single_clip_has_nothing_to_be_held_against():
    [only] = _judge([ANNA]).clips
    assert only.ok and only.distance is None
    assert _judge([]).clips == []
