"""A fallback that answers in another language is not an answer.

Parakeet takes no language. Asked because Kroko had heard nothing, it made
"Yeah.", "This is so" or "No." out of false alarms, and the conversation
agent answered that. In the log of December 2026, 18 of the 28 texts it had
for a silence of Kroko's were not German.
"""

from __future__ import annotations

import asyncio
import itertools
from types import SimpleNamespace

import pytest

import murdock.api.routes_stt_services as routes
from murdock.core.language_guard import (
    GIVEAWAYS,
    OWN,
    REASON_LANGUAGE,
    REASON_NO_WORDS,
    in_another_language,
    unusable_answer,
)
from murdock.core.stt_services import KIND_WYOMING, SttRoles
from test_stt_patience import _answer, _setup
from test_stt_roles_runtime import _chain, _chain_handler, _service


@pytest.mark.parametrize("text", [
    "Yeah.", "No.", "Yes.", "What?", "Nine.", "This is so", "But I think you",
    "Good morning.", "Thank you.", "It's in the United States.", "I'm not",
    "We have any bigger.", "Uh initiative.", "Non.", "Да, конечно.",
])
def test_another_language_is_told_by_its_giveaways(text):
    assert unusable_answer(text, "de") == REASON_LANGUAGE


@pytest.mark.parametrize("text", [
    "Licht an.", "Timer stop.", "Timer fünf Minuten.", "Salat is fertig.",
    "Okay.", "Danke.", "Nein.", "Mhm.", "Musik aus", "Wie geht's dir?",
    "Rollladen hoch", "Sorry", "100 %", "5",
    # German around English words is German.
    "Spiele This Is What You Came For.", "Yeah, mach das Licht an.",
    "Now wie geht's dir?", "Mach mal Can't Stop the Feeling an",
    # A title standing alone is made of words that give nothing away.
    "The Lord of the Rings.", "La La Land",
])
def test_german_and_neutral_texts_pass(text):
    assert unusable_answer(text, "de") is None


@pytest.mark.parametrize("text", ["Hmm.", "Um", "Uh, uh.", "S.", "...", "?"])
def test_sounds_are_not_an_answer(text):
    assert unusable_answer(text, "de") == REASON_NO_WORDS


def test_a_known_name_in_its_own_spelling_makes_it_a_command():
    text = "Have The Frame"
    assert in_another_language(text, "de")
    assert not in_another_language(text, "de", lambda: ["The Frame"])
    # The room "Bad" is not in "that's bad".
    assert in_another_language("That's bad.", "de", lambda: ["Bad"])


def test_the_names_are_only_asked_for_when_they_matter():
    def never():
        raise AssertionError("read the vocabulary for a German command")

    assert unusable_answer("Schalte das Licht an", "de", never) is None


def test_the_language_code_may_carry_a_region_and_unknown_ones_are_not_judged():
    assert in_another_language("Yeah.", "de-DE")
    assert in_another_language("Das ist nicht gut", "en")
    assert not in_another_language("Turn on the light", "en")
    assert not in_another_language("Yeah.", "sv")
    assert not in_another_language("Yeah.", None)


def test_no_word_speaks_for_two_sides():
    for own, words in OWN.items():
        for lang, given in GIVEAWAYS.items():
            assert lang == own or not words & given, (own, lang, words & given)
    # What German shares with English must not be a giveaway of either.
    shared = "in an am so was will is um also man all hat war die".split()
    for lang, word in itertools.product(GIVEAWAYS, shared):
        assert word not in GIVEAWAYS[lang]


# --- in the chain ---------------------------------------------------------------


def test_a_foreign_answer_does_not_break_a_silence():
    kroko = _service(1, "Parakeet", kind=KIND_WYOMING)
    fake, _ = _chain_handler([kroko], {1: "This is so"}, unusable={"This is so"})
    assert _chain(fake, "empty") == ""
    assert fake._rescued_by is None
    assert fake._discarded == [
        {"engine": "Parakeet", "text": "This is so", "reason": "language"}
    ]


@pytest.mark.parametrize("reason", ["empty", "error"])
def test_a_foreign_answer_hands_on_to_the_next_service(reason):
    a, b = _service(1, "Parakeet"), _service(2, "Cloud")
    fake, log = _chain_handler([a, b], {1: "Yeah.", 2: "Licht an"}, unusable={"Yeah."})
    assert _chain(fake, reason) == "Licht an"
    assert fake._rescued_by == "Cloud" and log == ["Parakeet", "Cloud"]


def test_a_foreign_stand_in_leaves_the_answer_to_a_slow_main(tmp_path):
    ctx, handler, *_ = _setup(
        tmp_path, main=("Licht an", 0.4), fallback=("But I think you", 0.01), patience=0.1,
    )
    handler._language = "de"
    ctx.get_stt_language = lambda: "de"
    text, _ = _answer(handler)
    assert text == "Licht an"
    assert handler._timing_with_rescue()["discarded"][0]["text"] == "But I think you"


def test_the_switch_is_on_by_default_and_survives_a_page_that_ignores_it(tmp_path):
    ctx, *_ = _setup(tmp_path)
    assert ctx.unusable_answer("Yeah.", "de") == REASON_LANGUAGE
    roles = ctx.stt_services.roles()
    ctx.stt_services.set_roles(SttRoles(
        main=roles.main, fallbacks=roles.fallbacks, fallback_same_language=False,
    ))
    assert ctx.unusable_answer("Yeah.", "de") is None
    ctx.is_service_remote = lambda s: False
    body = routes.RolesModel(main=roles.main, fallbacks=roles.fallbacks)
    out = asyncio.run(routes.set_roles(body, ctx))
    assert out.roles.fallback_same_language is False
    body.fallback_same_language = True
    assert asyncio.run(routes.set_roles(body, ctx)).roles.fallback_same_language is True


def test_the_check_never_costs_an_answer():
    from murdock.core.context import AppContext

    def broken():
        raise RuntimeError("no database")

    fake = SimpleNamespace(
        stt_services=SimpleNamespace(roles=lambda: SttRoles()),
        get_stt_language=lambda: "de", get_canonicalizer_terms=broken,
    )
    assert AppContext.unusable_answer(fake, "Yeah.", "de") is None
