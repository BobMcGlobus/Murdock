"""A refused wake word a known voice would have accepted: noted, not acted on.

openWakeWord refused real calls at 0.26 and 0.31 while the voice was clearly
known. Whether "in doubt, a known voice counts" holds up is to be seen on wake
words it was not fitted to, so for now the rule only writes down its answer.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from test_wake_proxy import _add_model, _drive, _Model, _proxy, _satori, _settle, _Tools
from wyoming_murdock.wake_cascade import ACCEPTED, REJECTED, StageResult
from wyoming_murdock.wake_proxy import SpeakerView, WakeProxy

_OWW, _VSWW = "model:o", "model:v"


def _would(*scores, verdict=REJECTED, distance=0.45, nearest="Jonas"):
    """The rule's answer; ``scores`` are (stage, score, threshold)."""
    proxy = SimpleNamespace(models=SimpleNamespace(
        meta={"o": {"kind": "oww"}, "v": {"kind": "vsww"}}))
    stages = {sid: StageResult(id=sid, kind="model", role="required", verdict=REJECTED,
                               score=score, threshold=thr) for sid, score, thr in scores}
    record = SimpleNamespace(verdict=verdict, stages=stages)
    view = SpeakerView(nearest=nearest, distance=distance)
    return WakeProxy._voice_would_accept(proxy, record, view)


def test_a_model_in_doubt_and_a_known_voice_together_would_accept():
    assert _would((_OWW, 0.3066, 0.95)) == {
        "speaker": "Jonas", "distance": 0.45, "stage": _OWW, "score": 0.3066}
    # The model that came nearest to its own threshold is named.
    assert _would((_OWW, 0.3, 0.95), (_VSWW, 7.7, 8.0))["stage"] == _VSWW


@pytest.mark.parametrize("scores, kw", [
    ([(_OWW, 0.07, 0.95)], {}),                       # no doubt: nothing like it
    ([(_VSWW, 5.9, 8.0)], {}),
    ([(_OWW, None, 0.95)], {}),                       # no trace of the word
    ([], {}),
    ([(_OWW, 0.4, 0.95)], {"distance": 0.63}),        # a stranger, or the TV
    ([(_OWW, 0.4, 0.95)], {"distance": None}),
    ([(_OWW, 0.4, 0.95)], {"nearest": None}),
    ([(_OWW, 0.4, 0.95)], {"verdict": ACCEPTED}),     # nothing to rescue
])
def test_it_stays_silent_otherwise(scores, kw):
    assert _would(*scores, **kw) is None


def test_the_note_lands_in_the_log_and_the_report_but_changes_nothing(tmp_path):
    proxy = _proxy(tmp_path, tools=_Tools())
    proxy.prints.update_settings(min_samples=1)
    proxy.prints.add(1, "Jonas", _Tools().wake_vec, source="enroll")
    _add_model(proxy, model=_Model(accepted=False, score=6.4))
    _satori(proxy, {"kind": "model", "model": "satori-vsww-1", "role": "required"})
    with TestClient(proxy.build_app()) as client:
        events = _drive(client, phrase="Satori")
        _drive(client, phrase="Satori")
        _settle(client, proxy)
    assert events[0]["type"] == "wake-word-rejected"
    row = proxy.records[0]
    assert row["verdict"] == "rejected"
    assert row["voice_would_accept"]["speaker"] == "Jonas"
    assert row["voice_would_accept"]["score"] == 6.4
    proxy.label_last("false", "rejected")
    totals = proxy.report(days=1)["totals"]
    assert totals["voice_would_accept"] == 2 and totals["voice_would_accept_false"] == 1
    assert totals["accepted"] == 0
