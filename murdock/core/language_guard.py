"""Whether a stand-in's transcript can be the answer at all.

Some engines take no language. Parakeet v3 picks one of 25 from the sound,
and a short German command, or a noise, comes back as "Yeah." or "But I
think you". Coming from a fallback, which is asked because the main heard
nothing, that puts words into a silence, and the conversation agent answers
them.

This is a word list and not a language detector: commands are two to five
words long, too short for one. A text counts as another language only when
it holds a word that gives that language away and nothing that speaks for
the pipeline's own. "Spiele The Sound of Silence" is German, and so is
"Salat is fertig". A title standing alone ("The Lord of the Rings") passes,
because articles and prepositions give nothing away here.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional

REASON_LANGUAGE = "language"
REASON_NO_WORDS = "no_words"


def _words(*lines: str) -> FrozenSet[str]:
    return frozenset(" ".join(lines).split())


#: Words that give a language away: pronouns, auxiliaries, question words,
#: yes and no. Left out is whatever titles are made of (the, of, and, la,
#: il), and whatever German borrows or shares (is, so, was, will, okay,
#: sorry, stop, ciao). "Nine" is how an English ear writes "Nein".
GIVEAWAYS: Dict[str, FrozenSet[str]] = {
    "en": _words(
        "i you she it we they my your our their him them",
        "this that these those what when where why which how",
        "have has had does did don't doesn't didn't can't won't isn't",
        "wasn't aren't are were been would could should",
        "because but if or than very any something anything nothing",
        "yes yeah yep nope no nine thank thanks please good morning",
        "let uh there here think know",
    ),
    "de": _words(
        "ich nicht ist und das der ein eine wie wir mir dir mich dich",
        "bitte danke nein ja auf für schalte spiele geht gibt habe haben",
        "kannst kann soll wird noch schon aus",
    ),
    "fr": _words("oui non merci bonjour c'est est pas vous nous avec pour"),
    "es": _words("sí gracias está qué muy pero usted buenos"),
    "it": _words("sì non sono questo perché buongiorno"),
    "nl": _words("het een niet ik jij hij maar geen goed zijn"),
}

#: What speaks for the pipeline's own language: its giveaways and the words
#: commands are made of. Words that turn up in English sentences as well
#: (in, an, am, so, was, will, um, also, man) speak for neither side.
#: Only these languages can be guarded; for any other nothing is judged.
OWN: Dict[str, FrozenSet[str]] = {
    "de": GIVEAWAYS["de"] | _words(
        "die den dem des einen einem einer eines kein keine keinen keinem",
        "du er es ihr sich uns euch ihm ihn ihnen mein meine meinen meinem",
        "meiner dein deine deinen sein seine ihre unser bin bist sind seid",
        "war waren hab hast hat hatte werde wirst werden wurde können",
        "könnt könnte könntest willst wollen wollte möchte möchtest sollst",
        "sollen sollte muss musst darf mag magst nichts nie nur auch mal",
        "doch nee nö dank bei beim bis durch gegen im ins mit nach ohne",
        "seit über unter vom von vor zu zum zur zwischen oder aber denn",
        "weil dass ob wenn als wo wer wann warum wieso welche welcher",
        "welches welchen da dort dann jetzt gleich heute gestern abend",
        "nacht immer wieder weiter sehr ganz viel mehr weniger etwas alle",
        "alles beide halbe guten gute gut tag hallo tschüss gerade eben",
        "bald später vorher hoch runter lauter leiser heller dunkler",
        "wärmer kälter schalt schalten ausschalten einschalten mach mache",
        "machen stell stelle stellen spiel spielen zeig zeige sag sage",
        "erzähl erzähle öffne schließe starte stoppe stopp beende fahre",
        "hochfahren runterfahren lösche weck wecke wecker licht lichter",
        "lampe musik fernseher uhr grad prozent minuten minute stunde",
        "stunden sekunden eins zwei drei vier fünf sechs sieben acht neun",
        "zehn elf zwölf zwanzig dreißig vierzig fünfzig hundert",
    ),
    "en": GIVEAWAYS["en"] | _words(
        "the a and of to on off is am be for from with at by up down out",
        "not can do go get turn play stop start pause next volume light",
        "lights lamp room kitchen bedroom bathroom office music timer",
        "alarm minute minutes hour hours second seconds set add open close",
        "lock unlock tell show give make me us all",
    ),
}

#: Letters only the pipeline's own language brings along.
_OWN_LETTERS = {"de": frozenset("äöüß")}

#: Sounds, not words. "Mhm" is missing on purpose: it can mean yes.
_FILLERS = _words("hm hmm hmmm uh uhm um äh ähm öh öhm ah oh")

_WORD = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*")


def _tokens(text: str) -> List[str]:
    return _WORD.findall(text.replace("’", "'").lower())


def _forms(tokens: Iterable[str]) -> set:
    """The words, and what stands before an apostrophe ("geht's", "it's")."""
    out = set()
    for token in tokens:
        out.add(token)
        if "'" in token:
            out.add(token.split("'", 1)[0])
    return out


def _mostly_other_script(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    foreign = sum(1 for c in letters if not unicodedata.name(c, "").startswith("LATIN"))
    return bool(letters) and foreign * 2 > len(letters)


def _names_one_of(text: str, names: Iterable[str]) -> bool:
    """Whether a known name stands in the text, in its own spelling: the
    room "Bad" is not in "that's bad"."""
    for name in names:
        name = (name or "").strip()
        if len(name) >= 3 and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            return True
    return False


def in_another_language(
    text: str, language: Optional[str],
    known: Optional[Callable[[], Iterable[str]]] = None,
) -> bool:
    """Whether ``text`` is in another language than ``language``.

    ``known`` supplies the names of devices and rooms; a text holding one
    of them is a command, whatever its other words. It is asked only when
    the text would otherwise count as another language.
    """
    own = re.split(r"[-_]", (language or "").strip().lower())[0]
    if own not in OWN:
        return False
    if _mostly_other_script(text):
        return True
    words = _forms(_tokens(text))
    if words & OWN[own] or _OWN_LETTERS.get(own, frozenset()) & set(text.lower()):
        return False
    if not any(words & given for lang, given in GIVEAWAYS.items() if lang != own):
        return False
    return not (known is not None and _names_one_of(text, known()))


def unusable_answer(
    text: str, language: Optional[str],
    known: Optional[Callable[[], Iterable[str]]] = None,
) -> Optional[str]:
    """Why a stand-in's ``text`` cannot be the answer, or None if it can."""
    if not any(c.isalnum() for c in text):
        return REASON_NO_WORDS
    tokens = _tokens(text)
    if (
        tokens
        and not any(c.isdigit() for c in text)
        and all(len(t) == 1 or t in _FILLERS for t in tokens)
    ):
        return REASON_NO_WORDS
    if in_another_language(text, language, known):
        return REASON_LANGUAGE
    return None


__all__ = [
    "GIVEAWAYS",
    "OWN",
    "REASON_LANGUAGE",
    "REASON_NO_WORDS",
    "in_another_language",
    "unusable_answer",
]
