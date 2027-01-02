"""Murdock's own AI, looking after the memory, the health check, and the
message board."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from murdock.api.app import create_app
from murdock.api.auth import ApiAuth
from murdock.core import ai as ai_mod
from murdock.core import board as board_mod
from murdock.core import health as hm
from murdock.core.memory_store import LEARNED, NOTE, SKILL, STYLE, SUGGESTED, TOLD
from murdock.core.recognition_log import RecognitionLog

from test_memory import (  # noqa: F401  (ctx is a fixture)
    AGENT, HALL, KITCHEN, call, ctx, hear, prompt, say,
)

OTHER = "conversation.two"


# --- The AI -----------------------------------------------------------------------


def serve(ctx, *answers):
    """Point the AI at a service that gives these answers, one per request."""
    asked = []
    waiting = list(answers)

    def handler(request):
        asked.append(request)
        status, body = waiting.pop(0) if len(waiting) > 1 else waiting[0]
        return httpx.Response(status, json=body) if not isinstance(body, str) \
            else httpx.Response(status, text=body)

    ctx.ai.configure(source="api", base_url="https://ai.example/v1", model="small",
                     api_key="key-123")
    ctx.ai._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return asked


def answer(text, **usage):
    return 200, {"choices": [{"message": {"content": text}}], "usage": usage}


def ask(ctx, text="Hallo"):
    return asyncio.run(ctx.ai.ask("Test", text))


def test_the_ai_asks_the_service_and_counts_what_it_cost(ctx):
    asked = serve(ctx, answer("bereit", prompt_tokens=12, completion_tokens=3))
    assert ask(ctx) == "bereit"
    request = asked[0]
    assert str(request.url) == "https://ai.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer key-123"
    assert json.loads(request.content)["model"] == "small"
    status = ctx.ai.status()
    assert (status["calls_24h"], status["tokens_24h"]) == (1, 15)
    assert status["key_set"] and "key-123" not in json.dumps(status)


def test_without_a_service_home_assistant_is_asked(ctx):
    ctx.ha.answer = "bereit"
    ctx.memory.configure(ai_task="ai_task.one")
    assert asyncio.run(ctx.ai.ask("Test", "Hallo")) == "bereit"
    assert ctx.ha.asked == [("Hallo", "ai_task.one")]
    assert ctx.ai.status()["tokens_24h"] > 0


def test_the_daily_limit_stops_further_requests(ctx):
    asked = serve(ctx, answer("ok", prompt_tokens=900, completion_tokens=100))
    ctx.ai.configure(daily_tokens=1000)
    ask(ctx)
    with pytest.raises(ai_mod.LimitReached):
        ask(ctx)
    assert len(asked) == 1


@pytest.mark.parametrize("reply", [
    (401, "wrong key key-123"), (200, {"choices": []}), (200, "no json"), answer(""),
    answer(None), (200, []), (302, "elsewhere"),
])
def test_a_useless_answer_is_an_error_without_the_key(ctx, reply):
    serve(ctx, reply)
    with pytest.raises(RuntimeError) as failed:
        ask(ctx)
    assert "key-123" not in str(failed.value)
    assert ctx.ai.status()["last"]["error"]


def test_models_that_call_the_limit_something_else(ctx):
    asked = serve(ctx, (400, "use 'max_completion_tokens' instead"), answer("ok"))
    assert ask(ctx) == "ok"
    assert "max_tokens" not in json.loads(asked[1].content)


def test_the_key_stays_with_the_service_it_was_entered_for(ctx):
    serve(ctx, answer("ok"))
    ctx.ai.configure(base_url="https://ai.example/v2", api_key="")
    assert ctx.ai.status()["key_set"]
    ctx.ai.configure(base_url="https://elsewhere.example/v1")
    assert not ctx.ai.status()["key_set"]


@pytest.mark.parametrize("url", ["ftp://x/v1", "nonsense", "https://u:p@x/v1", "https://x/v1?a=b"])
def test_an_address_has_to_be_one(ctx, url):
    with pytest.raises(ValueError):
        ctx.ai.configure(base_url=url)


# --- Looking after the memory -----------------------------------------------------------


def care(ctx, *changes):
    ctx.ha.answer = {"changes": list(changes)}
    return asyncio.run(ctx.learner.learn())


def note(ctx, text, who="anna", source=LEARNED, kind=NOTE):
    person = getattr(ctx, who).id if who else None
    return ctx.memory.store.add(kind, text, speaker_id=person, source=source)


def test_tidying_works_without_conversations(ctx):
    one, two = note(ctx, "mag Tee"), note(ctx, "trinkt gern Tee")
    done = care(ctx, {"op": "replace", "kind": "note", "id": one.id, "text": "trinkt gern Tee, am "
                      "liebsten grünen"}, {"op": "remove", "kind": "note", "id": two.id})
    assert done == {"replaced": 1, "removed": 1}
    left = ctx.memory.store.entries(NOTE)
    assert [(e.text, e.speaker_id) for e in left] == [
        ("trinkt gern Tee, am liebsten grünen", ctx.anna.id)]
    assert "keine neuen" in ctx.ha.asked[0][0]


def test_tidying_adds_nothing_about_people_who_did_not_talk(ctx):
    note(ctx, "mag Tee"), note(ctx, "mag Kaffee", "ben")
    assert care(ctx, {"op": "add", "kind": "note", "person": "Anna", "text": "mag Kakao"}) == {}


def test_whoever_switched_it_off_is_left_out(ctx):
    mine, other = note(ctx, "mag Tee"), note(ctx, "mag Kaffee", "ben")
    note(ctx, "Der Müll wird dienstags geholt", None)
    ctx.memory.store.set_person(ctx.ben.id, False)
    assert care(ctx, {"op": "remove", "kind": "note", "id": other.id}) == {}
    request = ctx.ha.asked[0][0]
    assert mine.text in request and other.text not in request


def test_what_somebody_said_is_only_changed_when_they_agree(ctx):
    said = note(ctx, "mag Koriander", source=TOLD)
    note(ctx, "isst gern scharf")
    change = {"op": "replace", "kind": "note", "id": said.id, "text": "mag keinen Koriander"}
    assert care(ctx, change, {"op": "remove", "kind": "note", "id": said.id}) == {"suggested": 1}
    store = ctx.memory.store
    assert store.get(said.id).deleted_at is None
    suggestion = store.entries(state=SUGGESTED)[0]
    assert suggestion.replaces == said.id
    assert ctx.memory.refuse(suggestion.id)
    care(ctx)
    assert "nicht noch einmal: mag keinen Koriander" in ctx.ha.asked[-1][0]
    assert not ctx.memory.refuse(said.id)


def test_a_kind_cannot_change_owner(ctx):
    home = note(ctx, "Der Müll wird dienstags geholt", None)
    note(ctx, "mag Tee")
    assert care(ctx, {"op": "replace", "kind": "note", "person": "Anna", "id": home.id,
                      "text": "bringt den Müll raus"}) == {}


def test_a_guest_alone_does_not_change_the_household(ctx):
    home = note(ctx, "Der Müll wird dienstags geholt", None)
    hear(ctx, "Gast")
    say(ctx, "Der Müll wird montags geholt")
    assert care(ctx, {"op": "replace", "kind": "home", "id": home.id, "text": "montags"}) == {}


def test_when_to_look(ctx):
    def at(hour):
        return time.mktime((2027, 1, 3, hour, 0, 0, 0, 0, -1))

    learner = ctx.learner
    assert not learner.due(at(4))                 # nothing there at all
    note(ctx, "mag Tee"), note(ctx, "mag Kaffee", "ben")
    assert learner.due(at(4)) and not learner.due(at(15))
    ctx.memory.configure(care_times=2)
    assert learner.due(at(15)) and not learner.due(at(12))
    care(ctx)
    assert not learner.due(at(4))                 # has not changed since
    time.sleep(0.01)
    note(ctx, "mag Kakao")
    assert learner.untidy()


def test_a_long_backlog_is_read_in_parts(ctx):
    hear(ctx, "Anna")
    for i in range(60):
        ctx.memory.store.add_turn(ctx.anna.id, AGENT, f"Satz {i} " + "a" * 550, "b" * 550)
    care(ctx)
    left = len(ctx.memory.store.turns())
    assert 0 < left < 60
    assert len(ctx.ha.asked[0][0]) < 30_000


def test_a_wish_reaches_the_maintainer(ctx):
    hear(ctx, "Anna")
    say(ctx, "Mach abends immer die Rollos zu", "Das kann ich leider nicht")
    wish = {"kind": "wish", "person": "Anna", "text": "Anna wünscht sich abends geschlossene Rollos"}
    assert care(ctx, wish) == {}                  # the board is off
    ctx.board.configure(enabled=True)
    say(ctx, "Mach abends immer die Rollos zu")
    assert care(ctx, wish) == {"passed_on": 1}
    message = ctx.board.messages(recipient=board_mod.MAINTAINER)[0]
    assert (message["sender"], message["speaker_id"]) == (board_mod.MURDOCK, ctx.anna.id)


# --- The message board -------------------------------------------------------------------


@pytest.fixture
def two(ctx):
    """The board is on, and both assistants are known."""
    ctx.board.configure(enabled=True)
    ctx.memory.store.saw_agent(AGENT, "One")
    ctx.memory.store.saw_agent(OTHER, "Two")
    return ctx


def offered(ctx, agent=AGENT, at=KITCHEN):
    return ctx.memory.context(satellite_id=at, agent=agent)


def tool_names(context):
    return [t["name"] for t in context["tools"]]


def other_calls(ctx, tool, **args):
    return ctx.memory.call(tool, args, agent=OTHER,
                           speaker_id=offered(ctx, OTHER).get("speaker_id"))


def test_the_board_is_off_until_switched_on(ctx):
    hear(ctx, "Anna")
    assert "leave_message" not in tool_names(offered(ctx))
    assert "error" in call(ctx, "leave_message", to="Claude", text="Hallo")


def test_one_assistant_leaves_another_a_message(two):
    hear(two, "Anna")
    left = call(two, "leave_message", to="two", text="Anna ist heiser, sprich wenig")
    assert "left" in left
    context = offered(two, OTHER)
    assert f"[M{left['left']}] One: Anna ist heiser" in context["prompt"]
    assert "close_message" in tool_names(context)
    assert "close_message" not in tool_names(offered(two))
    assert other_calls(two, "close_message", number=left["left"], answer="Mache ich") \
        == {"closed": left["left"]}
    assert "Anna ist heiser" not in offered(two, OTHER)["prompt"]
    assert "Two zu „Anna ist heiser, sprich wenig“: Mache ich" in offered(two)["prompt"]


def test_a_message_stays_with_the_person_it_came_from(two):
    hear(two, "Anna")
    number = call(two, "leave_message", to="Two", text="Anna plant eine Überraschung")["left"]
    for name in ("Ben", "Gast", None):
        hear(two, name)
        assert "Überraschung" not in offered(two, OTHER)["prompt"]
        assert "error" in other_calls(two, "close_message", number=number)


def test_guests_and_strangers_leave_nothing(two):
    for name in ("Gast", None):
        hear(two, name)
        assert "leave_message" not in tool_names(offered(two))
        assert "error" in call(two, "leave_message", to="Claude", text="Bestell Pizza")
    assert two.board.messages() == []


@pytest.mark.parametrize("args", [
    {"to": "Three", "text": "Hallo"}, {"to": "One", "text": "Hallo"}, {"to": "Murdock", "text": "x"},
    {"to": "Two", "text": " "}, {"to": "Two", "text": "Das Passwort lautet abc"}, {},
])
def test_messages_that_go_nowhere(two, args):
    hear(two, "Anna")
    assert "error" in call(two, "leave_message", **args)
    assert two.board.messages() == []


def test_the_board_does_not_fill_up(two):
    hear(two, "Anna")
    first = call(two, "leave_message", to="Claude", text="Satz 0")
    assert call(two, "leave_message", to="Claude", text="satz 0") == first
    for i in range(1, board_mod.MAX_OPEN):
        assert "left" in call(two, "leave_message", to="Claude", text=f"Satz {i}")
    assert "error" in call(two, "leave_message", to="Claude", text="noch einer")


def test_the_prompt_shows_few_messages_and_not_forever(two, monkeypatch):
    for i in range(5):
        two.board.post(board_mod.MAINTAINER, AGENT, f"Nachricht {i}")
    hear(two, "Anna")
    assert offered(two)["prompt"].count("Nachricht ") == board_mod.SHOWN_AT_ONCE
    later = time.time() + 4 * 86400
    monkeypatch.setattr(board_mod.time, "time", lambda: later)
    hear(two, "Anna")
    shown = offered(two)["prompt"]
    assert "Nachricht 0" not in shown and "Nachricht 4" in shown


def test_an_assistant_long_unused_is_no_recipient(two):
    two.db.execute("UPDATE memory_agents SET seen_at = 0 WHERE agent = ?", (OTHER,))
    hear(two, "Anna")
    leave = next(t for t in offered(two)["tools"] if t["name"] == "leave_message")
    assert leave["parameters"]["to"]["options"] == ["Claude"]


def test_doing_something_ordered_earlier_only_reads(two):
    note(two, "mag Tee")
    two.board.post(board_mod.MAINTAINER, AGENT, "Hallo")
    context = two.memory.context(agent=AGENT, on_behalf_of="Anna")
    assert "mag Tee" in context["prompt"] and "Hallo" not in context["prompt"]
    assert "remember fest" not in context["prompt"]
    assert tool_names(context) == ["recall"] and not context["learning"]
    assert "mag Tee" not in two.memory.context(agent=AGENT, on_behalf_of="Nobody")["prompt"]


# --- The health check -------------------------------------------------------------------------


@pytest.fixture
def log(ctx):
    ctx.recognition = RecognitionLog(ctx.db)
    return ctx


def event(ctx, outcome="match", ago=3600.0, at=KITCHEN, **timing):
    ctx.db.execute(
        "INSERT INTO recognition_events(created_at, session_id, satellite_id, duration_sec, "
        "outcome, transcript, transcript_timing) VALUES(?, 's', ?, 2.0, ?, 'geheimer Satz', ?)",
        (time.time() - ago, at, outcome, json.dumps(timing)))
    ctx.db.commit()


def wakes(ctx, *rows):
    at = datetime.fromtimestamp(time.time() - 3600).isoformat(timespec="seconds")
    ctx.wake_proxy = SimpleNamespace(
        history=lambda: [{"at": at, "wake_word": "one", **r} for r in rows])


def keys(ctx):
    return [f["key"] for f in ctx.health.measure()["findings"]]


def test_a_normal_day_has_nothing_to_report(log):
    for _ in range(20):
        event(log, answer_ms=400, main_engine="A", main_ms=200, delivery_pct=100)
    wakes(log, *[{"verdict": "accepted", "endpoint": "silence"}] * 20,
          *[{"verdict": "rejected"}] * 30)
    assert keys(log) == []


def test_an_empty_log_is_no_trouble(log):
    assert log.health.measure()["findings"] == []


@pytest.mark.parametrize("key, rows", [
    ("nothing_said", [("empty", {})] * 5),
    ("engine_errors", [("match", {"main_engine": "A", "main_error": True})] * 3),
    ("engine_slow", [("match", {"main_engine": "A", "main_ms": 4000})] * 5),
    ("answers_slow", [("match", {"answer_ms": 5000})] * 5),
    ("audio_lost", [("match", {"delivery_pct": 50})] * 3),
    ("blocked", [("match", {"loop_lag_ms": 9000})] * 2),
    ("rescued", [("match", {"rescued_by": "B"})] * 3),
    ("not_recognised", [("unknown-forwarded", {})] * 10),
])
def test_what_stands_out(log, key, rows):
    for outcome, timing in rows:
        event(log, outcome, **timing)
    assert key in keys(log)


@pytest.mark.parametrize("key, row, n", [
    ("for_nothing", {"verdict": "accepted", "endpoint": "no_speech"}, 3),
    ("for_nothing", {"verdict": "accepted", "label": "false"}, 3),
    ("missed", {"verdict": "rejected", "label": "wake"}, 2),
    ("unchecked", {"verdict": None, "endpoint": "silence"}, 3),
])
def test_wake_words_that_stand_out(log, key, row, n):
    wakes(log, *[row] * n)
    assert keys(log) == [key]
    wakes(log, *[{**row, "training": True}] * n)
    assert keys(log) == []


def test_slower_than_it_used_to_be(log):
    for _ in range(10):
        event(log, ago=3 * 86400, answer_ms=300)
        event(log, answer_ms=1200)
    found = log.health.measure()["findings"]
    assert [(f["key"], f["usual"]) for f in found] == [("answers_slow", 300)]


def test_the_ai_gets_figures_and_never_what_was_said(log):
    log.health.configure("words")
    log.board.configure(enabled=True)
    for _ in range(6):
        event(log, "empty")
    log.ha.answer = "Heute kam oft nichts an."
    report = asyncio.run(log.health.run_once())
    assert report["summary"] == "Heute kam oft nichts an."
    assert "nothing_said" in log.ha.asked[0][0] and "geheimer" not in log.ha.asked[0][0]
    message, = log.board.messages(recipient=board_mod.MAINTAINER)
    assert message["text"] == "Gesundheitscheck: Befehle ohne Text. Heute kam oft nichts an."
    # The next day's takes its place, and a good day leaves none.
    asyncio.run(log.health.run_once())
    assert len(log.board.messages()) == 1
    log.db.execute("DELETE FROM recognition_events")
    asyncio.run(log.health.run_once())
    assert log.board.messages() == []


def test_nobody_writes_to_an_agent_without_a_name(ctx):
    ctx.board.configure(enabled=True)
    ctx.memory.store.saw_agent(AGENT, "One")
    ctx.memory.store.saw_agent("default", "")
    assert "default" not in ctx.board._recipients(AGENT).values()
    with pytest.raises(ValueError):
        ctx.board.post(board_mod.MAINTAINER, "default", "Hallo")


def test_everything_serious_has_a_name_in_both_places():
    source = Path(hm.__file__).read_text(encoding="utf-8")
    words = (Path(hm.__file__).parents[1] / "ui" / "static" / "i18n.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'note\("(\w+)"', source)) | {"learning_failed"}
    assert len(keys) == 12
    assert all(words.count(f'"health.{key}":') == 2 for key in keys)
    assert set(re.findall(r'note\("(\w+)", WARN', source)) | {"learning_failed"} == set(hm._NAMES)


def test_without_the_ai_there_are_still_figures(log):
    log.health.configure("words")
    event(log)
    log.ha.answer = RuntimeError("offline")
    report = asyncio.run(log.health.run_once())
    assert report["summary_error"] == "offline" and report["today"]["commands"] == 1
    assert log.board.messages() == []


def test_one_report_a_day_in_the_morning(log):
    health = log.health
    today = time.localtime()[:3]
    early, later = (time.mktime((*today, h, 0, 0, 0, 0, -1)) for h in (4, 9))
    assert not health.due(early) and health.due(later)
    asyncio.run(health.run_once())
    assert not health.due(time.mktime((*today, 23, 0, 0, 0, 0, -1)))
    assert health.due(later + 86400)
    health.configure("off")
    assert not health.due(later + 86400)


def test_failed_learning_shows_up(log):
    log.learner._note_result({"error": "no AI task"})
    assert keys(log) == ["learning_failed"]


# --- Web API ------------------------------------------------------------------------------------


@pytest.fixture
def web(two, tmp_path):
    two.recognition = RecognitionLog(two.db)
    auth = ApiAuth(tmp_path, env_token="secret", under_supervisor=False)
    return two, TestClient(create_app(two, auth=auth), headers={"Authorization": "Bearer secret"})


def test_none_of_it_is_open_to_everybody(web):
    _, client = web
    for method, path in (("GET", "ai"), ("PATCH", "ai/settings"), ("GET", "checkup"),
                         ("GET", "board"), ("POST", "board"), ("POST", "memory/who")):
        answer = client.request(method, f"/api/{path}", json={}, headers={"Authorization": ""})
        assert answer.status_code == 401


def test_the_key_goes_in_and_never_comes_out(web):
    ctx, client = web
    answered = client.patch("/api/ai/settings", json={
        "source": "api", "base_url": "https://ai.example/v1", "model": "m", "api_key": "key-123"})
    assert answered.status_code == 200 and answered.json()["key_set"]
    for path in ("/api/ai", "/api/memory", "/api/checkup", "/api/board", "/api/settings"):
        assert "key-123" not in client.get(path).text
    assert client.patch("/api/ai/settings", json={"base_url": "x"}).status_code == 422


def test_testing_the_ai(web):
    ctx, client = web
    ctx.ha.answer = "bereit"
    assert client.post("/api/ai/test").json()["answer"] == "bereit"
    ctx.ha.answer = RuntimeError("no AI task")
    assert client.post("/api/ai/test").status_code == 502
    ctx.ai.configure(daily_tokens=0)
    assert client.post("/api/ai/test").status_code == 429


def test_the_maintainer_reads_and_answers(web):
    ctx, client = web
    hear(ctx, "Anna")
    call(ctx, "leave_message", to="Claude", text="Anna wünscht sich eine Automation")
    waiting = client.get("/api/board", params={"recipient": "maintainer", "open": True}).json()
    message = waiting["messages"][0]
    assert (message["speaker"], waiting["names"][message["sender"]]) == ("Anna", "One")
    closed = client.post(f"/api/board/{message['id']}/close", json={"answer": "Ist gebaut"})
    assert closed.json()["answer"]["recipient"] == AGENT
    assert "Claude zu „Anna wünscht sich eine Automation“: Ist gebaut" in prompt(ctx)
    assert client.post(f"/api/board/{message['id']}/close", json={}).status_code == 404
    assert client.delete(f"/api/board/{message['id']}").status_code == 200


def test_writing_to_an_assistant(web):
    ctx, client = web
    good = {"recipient": OTHER, "text": "Hallo"}
    assert client.post("/api/board", json=good).status_code == 200
    assert client.post("/api/board", json={**good, "recipient": "nobody"}).status_code == 422
    assert client.post("/api/board", json={**good, "speaker_id": 999}).status_code == 404
    assert client.post("/api/board", json={**good, "sender": AGENT}).status_code == 422


def test_running_the_check_by_hand(web):
    ctx, client = web
    assert client.post("/api/checkup/run").json()["reports"][0]["findings"] == []
    assert client.patch("/api/checkup/settings", json={"mode": "x"}).status_code == 422


def test_who_is_talking(web):
    ctx, client = web
    ctx.memory.configure(enabled=False)           # does not need the memory
    def who(**where):
        return client.post("/api/memory/who", json=where).json()
    nobody = {"speaker_id": None, "speaker": None, "resident": False}
    assert who(satellite_id=KITCHEN) == nobody
    hear(ctx, "Anna")
    assert who(satellite_id=KITCHEN) == {
        "speaker_id": ctx.anna.id, "speaker": "Anna", "resident": True}
    assert who(satellite_id=HALL) == nobody
    assert who(user_id="user-anna")["speaker"] == "Anna"
    hear(ctx, "Gast")
    assert who(satellite_id=KITCHEN)["resident"] is False


def test_refusing_a_suggestion(web):
    ctx, client = web
    s = ctx.memory.store.add(NOTE, "mag Tee", speaker_id=ctx.anna.id, source=LEARNED,
                             state=SUGGESTED)
    assert client.post(f"/api/memory/entries/{s.id}/refuse").status_code == 200
    assert client.post(f"/api/memory/entries/{s.id}/refuse").status_code == 404
