"""A running conversation learns that somebody else is talking.

Loaded by path, like the other integration tests: no Home Assistant here.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest

_PATH = (pathlib.Path(__file__).resolve().parent.parent
         / "custom_components" / "murdock" / "conversations.py")
_SPEC = importlib.util.spec_from_file_location("murdock_conversations", _PATH)
conversations = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = conversations
_SPEC.loader.exec_module(conversations)
Told = conversations.Told


@pytest.fixture
def talk():
    talk = SimpleNamespace(voice=("Anna", 3))
    talk.log = SimpleNamespace(llm_api="prompt for Anna", content=[])
    talk.all = conversations.Conversations(lambda device: talk.voice, lambda: {"c1": talk.log})
    talk.all.told("c1", Told("kitchen", "agent", heard=("Anna", 3), speaker_id=1, learn=True))

    def say(role, text, **more):
        content = {"role": role, "content": text, **more}
        talk.log.content.append(SimpleNamespace(**content))
        return talk.all.on_event("c1", "content_added", {"content": content})

    talk.say = say
    return talk


def test_the_same_voice_keeps_its_prompt(talk):
    talk.say("user", "Licht an")
    assert talk.log.llm_api == "prompt for Anna"


def test_another_voice_gets_a_new_prompt(talk):
    talk.voice = ("Ben", 3)
    talk.say("user", "Licht an")
    assert talk.log.llm_api is None


def test_a_house_that_changed_gets_a_new_prompt_without_taking_anything_back(talk):
    house = ["Licht an"]
    talk.all.told("c1", Told("kitchen", "agent", heard=("Anna", 3), speaker_id=1,
                             scene="Licht an", look=lambda: house[0]))
    talk.log.content.append(Looked("recall", Result({"notes": 1})))
    talk.say("user", "Und jetzt?")
    assert talk.log.llm_api == "prompt for Anna"
    house[0] = "Licht aus"
    talk.say("user", "Ist das Licht noch an?")
    assert talk.log.llm_api is None and talk.log.content[0].result.data == {"notes": 1}


@dataclasses.dataclass(frozen=True)
class Result:
    data: dict


@dataclasses.dataclass(frozen=True)
class Looked:
    tool_name: str
    result: Result
    role: str = "tool_result"


@dataclasses.dataclass(frozen=True)
class LookedBefore:
    """Up to Home Assistant 2026.11."""

    tool_name: str
    tool_result: dict
    role: str = "tool_result"


def test_what_was_looked_up_for_one_person_is_not_there_for_the_next(talk):
    weather = Looked("GetWeather", Result({"is": "rain"}))
    talk.log.content = [Looked("recall", Result({"notes": "secret"})), weather,
                        LookedBefore("murdock__recall", {"notes": "secret"})]
    talk.say("user", "und morgen?")
    assert str(talk.log.content).count("secret") == 2
    talk.voice = ("Ben", 3)
    talk.say("user", "und morgen?")
    assert "secret" not in str(talk.log.content)
    assert talk.log.content[1] is weather


def test_an_incomplete_prompt_is_built_again(talk):
    talk.all.told("c1", Told("kitchen", "agent", heard=None))
    talk.say("user", "Licht an")
    assert talk.log.llm_api is None


def test_conversations_without_murdock_are_left_alone(talk):
    other = SimpleNamespace(llm_api="somebody else's", content=[])
    talk.log = other
    assert talk.all.on_event("c2", "content_added", {
        "content": {"role": "user", "content": "hi"}}) is None
    assert other.llm_api == "somebody else's"


def test_a_finished_exchange_is_handed_over_once(talk):
    assert talk.say("user", "Ich mag Tee") is None
    assert talk.say("assistant", "Moment", agent_id="agent", tool_calls=[{}]) is None
    assert talk.say("tool_result", None) is None
    done = talk.say("assistant", "Gemerkt.", agent_id="agent", tool_calls=None)
    assert (done.asked, done.answered, done.told.speaker_id) == ("Ich mag Tee", "Gemerkt.", 1)


@pytest.mark.parametrize("answer, agent", [
    ("Error: timeout", "agent"), ("(no response)", "agent"), ("", "agent"),
    ("Licht an", "conversation.home_assistant"),
])
def test_errors_and_other_agents_teach_nothing(talk, answer, agent):
    talk.say("user", "Ich mag Tee")
    assert talk.say("assistant", answer, agent_id=agent) is None


def test_without_consent_nothing_is_handed_over(talk):
    talk.all.told("c1", Told("kitchen", "agent", heard=("Anna", 3), learn=False))
    talk.say("user", "Ich mag Tee")
    assert talk.say("assistant", "Schön", agent_id="agent") is None


def test_an_ended_conversation_is_forgotten(talk):
    talk.all.on_event("c1", "deleted", {})
    assert talk.say("user", "hi") is None
    assert talk.log.llm_api == "prompt for Anna"
