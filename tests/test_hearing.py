"""Hearing mistakes: what the AI is shown, and which proposals survive."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from murdock.api.app import create_app
from murdock.api.auth import ApiAuth
from murdock.core import hearing as hm
from murdock.core.recognition_log import RecognitionLog

from test_memory import ctx  # noqa: F401  (ctx is a fixture)

COMMANDS = ["Timer neunten.", "Ich meine, Timer auf neunten bitte.", "Licht an", "Licht aus",
            "Wie spät ist es?", "Schalte Bad Lightstrip aus", "Mach die Heizung wärmer",
            "Erzähl mir einen Witz", "Wie wird das Wetter morgen?", "Spiel Musik in der Küche"]


@pytest.fixture
def heard(ctx):  # noqa: F811
    ctx.recognition = RecognitionLog(ctx.db)
    ctx.requests, ctx.asked_at, ctx.reply = [], [], []
    ctx.get_vocabulary_store().save_snapshot({
        "entities": [{"entity_id": "light.bett", "name": "Bett Lightstrip", "aliases": [],
                      "area": "Schlafzimmer", "domain": "light"}],
        "areas": [{"name": "Schlafzimmer"}], "floors": []})

    async def generate_data(task_name, instructions, entity_id=None, timeout=120.0):
        ctx.requests.append(instructions)
        ctx.asked_at.append(entity_id)
        if isinstance(ctx.reply, Exception):
            raise ctx.reply
        return json.dumps({"corrections": [{"wrong": w, "right": r} for w, r in ctx.reply]})

    ctx.ha.generate_data = generate_data
    for n, text in enumerate(COMMANDS * 2):
        said(ctx, text, ago=90000 - n * 3600)
    return ctx


def said(ctx, text, ago=60.0, outcome="match", **more):  # noqa: F811
    number = ctx.recognition.record(session_id="s", satellite_id="k", duration_sec=2.0,
                                    outcome=outcome, transcript=text, **more)
    ctx.db.execute("UPDATE recognition_events SET created_at = ? WHERE id = ?",
                   (time.time() - ago, number))
    ctx.db.commit()
    return number


def look(ctx, *reply):  # noqa: F811
    ctx.reply = list(reply)
    return asyncio.run(ctx.hearing.look())


def test_a_proposal_becomes_a_rule_once_somebody_agrees(heard):
    found, = look(heard, ("Timer neunten", "Timer neun Minuten"))
    assert found["count"] == 2
    assert found["examples"] == [{"before": "Timer neunten.", "after": "Timer neun Minuten."}]
    assert heard.get_stt_dictionary() == ""     # nothing happens by itself

    heard.set_stt_dictionary("a b -> c\n")
    assert heard.hearing.accept(found["id"]) and not heard.hearing.accept(found["id"])
    assert heard.get_stt_dictionary() == "a b -> c\nTimer neunten -> Timer neun Minuten"
    assert heard.get_enable_stt_dictionary() and not heard.hearing.open()


@pytest.mark.parametrize("wrong, right", [
    ("Timer zehnten", "Timer zehn Minuten"),        # nobody said that
    ("licht an", "Licht an."),                      # the same words
    ("Licht", "Nachtlicht an"), ("an", "aus"),      # (the second is too short)
    ("Bett Lightstrip", "Bad Lightstrip"),          # a real name
    ("neunten", "neunten Minuten"),                 # would keep growing
    ("Licht an", "Licht -> an"), ("Licht an", "#1"), ("", "x"), ("x" * 80, "y"), (None, 7),
    ("Licht an", "PIN 4711"),
])
def test_useless_rules_are_dropped(heard, wrong, right):
    if (wrong, right) == ("Licht", "Nachtlicht an"):
        for n in range(40):                         # a good part of all commands
            said(heard, f"Licht {n} heller", ago=500 + 200 * n)
    assert look(heard, (wrong, right)) == []


def test_no_rule_twice_and_none_that_was_refused(heard):
    first, = look(heard, ("Timer neunten", "Timer neun Minuten"))
    assert look(heard, ("timer neunten", "Timer 9 Minuten")) == []      # still open
    assert "Schon entschieden, nicht noch einmal: Timer neunten" in heard.requests[-1]
    heard.hearing.refuse(first["id"])
    assert look(heard, ("timer neunten", "timer neun minuten")) == []
    assert look(heard, ("Timer neunten", "Timer neunzehn"))             # another idea is fine
    heard.set_stt_dictionary("Timer neunten ~> Timer neun Minuten")
    assert heard.hearing.open() == []                                   # entered by hand


def test_what_the_ai_gets_to_see(heard):
    anna, ben = (s.name for s in heard.speakers.list_speakers()[:2])
    guest = next(s.name for s in heard.speakers.list_speakers() if s.role in hm.GUEST_ROLES)
    said(heard, "Was der Gast sagt", matched_speaker=guest)
    said(heard, "Was Anna sagt", matched_speaker=anna)
    said(heard, "Meine PIN ist 4711")
    said(heard, "Aus dem Fernseher", outcome="blocked-tv-noise")
    said(heard, "Von vorletztem Monat", ago=60 * 86400)
    number = said(heard, "Stell die Bose aus", ago=5)
    heard.recognition.add_shadow_result(number, service_id=1, engine="x", transcript="Stell die Dose aus", ms=1)
    heard.recognition.add_shadow_result(number, service_id=2, engine="y", transcript="stell die bose aus.", ms=1)
    look(heard)
    asked = heard.requests[-1]
    commands = asked.partition("steht zusammen:")[2]
    assert "Was Anna sagt\nStell die Bose aus (ein anderer Dienst verstand: Stell die Dose aus)" in commands
    for kept_back in ("Gast", "4711", "Fernseher", "vorletztem"):
        assert kept_back not in commands
    assert commands.count("Licht an") == 1 and "Namen: Bett Lightstrip, Schlafzimmer" in asked


def test_the_commands_only_go_to_the_ai_that_was_chosen(heard):
    look(heard)
    heard.memory.configure(ai_task="ai_task.at_home")
    look(heard)
    assert heard.asked_at == [None, "ai_task.at_home"]


def test_a_long_history_fits(heard):
    for n in range(900):
        said(heard, f"Befehl Nummer {n} " + "mit vielen Worten " * 12, ago=100 + 200 * n)
    look(heard)
    assert len(heard.requests[-1]) < hm.MAX_COMMANDS + hm.MAX_NAMES + 4000
    assert "Nummer 0 " in heard.requests[-1] and "Nummer 899 " not in heard.requests[-1]


def test_once_a_week_at_night(heard, monkeypatch):
    monkeypatch.setattr(hm, "HOURS", range(24))
    assert not heard.hearing.due()
    heard.hearing.configure(weekly=True)
    assert heard.hearing.due()
    look(heard)
    assert not heard.hearing.due() and heard.hearing.due(time.time() + 7 * 86400)
    heard.reply = RuntimeError("down")
    with pytest.raises(RuntimeError):
        asyncio.run(heard.hearing.look())
    assert not heard.hearing.due() and heard.hearing.due(time.time() + 2 * 86400)
    monkeypatch.setattr(hm, "HOURS", range(0))
    assert not heard.hearing.due(time.time() + 2 * 86400)


def test_the_api(heard, tmp_path):
    client = TestClient(create_app(heard, auth=ApiAuth(tmp_path, env_token="secret", under_supervisor=False)),
                        headers={"Authorization": "Bearer secret"})
    assert client.patch("/api/hearing/settings", json={"weekly": True}).json()["weekly"] is True
    heard.reply = [("Timer neunten", "Timer neun Minuten"), ("Bad Lightstrip", "Bett Lightstrip")]
    one, two = client.post("/api/hearing/run").json()["suggestions"]
    assert client.get("/api/status").json()["suggestions"] == {"memory": 0, "hearing": 2}
    assert client.post(f"/api/hearing/suggestions/{one['id']}/accept").status_code == 200
    assert client.post(f"/api/hearing/suggestions/{two['id']}/refuse").json()["suggestions"] == []
    assert client.post("/api/hearing/suggestions/9/accept").status_code == 404
    heard.reply = RuntimeError("no service")
    assert client.post("/api/hearing/run").status_code == 502
    heard.db.execute("DELETE FROM recognition_events")
    assert client.post("/api/hearing/run").status_code == 409
