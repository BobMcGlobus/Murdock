"""STT backend abstraction.

Murdock can obtain transcripts from three sources:

- **upstream** (default): proxy the audio to an external Wyoming STT
  service (faster-whisper, whisper, etc.) over a TCP socket, streaming
  live while the user is still speaking.
- **voxtral**: send the buffered audio to the Mistral Cloud API.
- **openai**: send the buffered audio to any OpenAI-compatible
  ``/v1/audio/transcriptions`` endpoint — OpenAI itself
  (gpt-4o-transcribe), Groq (whisper-large-v3-turbo), or a local
  OpenAI-compatible server such as speaches.

The handler asks the context for the active backend. Each cloud backend
exposes a single awaitable: given raw PCM audio → return text; failures
raise :class:`STTBackendError` so the caller can distinguish "the model
heard silence" from "the internet is down" — which is what makes the
local Wyoming fallback and the A/B shadow transcription possible.
"""

from __future__ import annotations

import asyncio
import io
import logging
import struct
import time
from typing import Optional

import httpx

_LOGGER = logging.getLogger("murdock.stt_backend")

#: Sampling temperature for every cloud transcription request.
#:
#: Whisper checks its own output against ``compression_ratio_threshold``
#: and ``log_prob_threshold`` after decoding, and on failure re-decodes
#: the whole clip at temperature 0.2 → 0.4 → 0.6 → 0.8 → 1.0. That is up
#: to six full passes, which is where multi-second outliers on otherwise
#: sub-second audio come from. Pinning temperature to 0 disables the
#: cascade: an utterance the model is unsure about now comes back wrong
#: quickly instead of wrong slowly, and for a voice assistant the bounded
#: latency is worth more than the retry.
_TEMPERATURE = 0

#: How long to keep listening after a Wyoming server's first transcript.
#:
#: A streaming recogniser sends a Transcript every time it firms up
#: another word, each longer than the last, and the one-shot helper used
#: to return the first one it saw — truncating the end of every
#: utterance. There is no "final" flag in the protocol to wait for, so
#: the end of the stream is inferred from a short silence. Long enough
#: that a server mid-sentence is not cut off, short enough to be
#: invisible on the local-fallback path.
_WYOMING_FINAL_GRACE = 0.35


class STTBackendError(RuntimeError):
    """A cloud transcription attempt failed (network, HTTP, timeout)."""


class STTNetworkError(STTBackendError):
    """The service could not be reached at all: DNS, refused, no route.

    Distinguished from an HTTP error or a slow reply because it is the
    one failure that says something about the network rather than the
    service. When a remote service fails this way the internet is
    probably down, and the fallback chain skips the other remote
    services instead of letting each one burn its own timeout.
    """


def _normalize_language(tag: Optional[str]) -> Optional[str]:
    """Reduce a BCP-47 tag to the ISO-639-1 code these endpoints expect.

    Home Assistant hands over whatever the pipeline is configured with,
    which is commonly a full tag like ``de-DE``. OpenAI's transcription
    API documents ISO-639-1, and a local Parakeet server that cannot
    match the tag falls back to its own default — English — which turns
    a German sentence into confident English nonsense rather than an
    error.
    """
    if not tag:
        return None
    code = str(tag).strip().replace("_", "-").split("-")[0].lower()
    return code or None


#: Region to assume for a bare language code. Growing ``xx`` into
#: ``xx-XX`` is right for de, fr, es, it, nl, pl … and wrong for these:
#: there is no en-EN or ja-JA, and Home Assistant answers a locale its
#: entity does not list with a bare 415. Only a guess — the entity's own
#: list, when it can be had, decides (see :func:`_pick_locale`).
_DEFAULT_REGION = {
    "en": "US", "pt": "BR", "zh": "CN", "ja": "JP", "ko": "KR",
    "sv": "SE", "da": "DK", "nb": "NO", "cs": "CZ", "el": "GR",
    "uk": "UA", "he": "IL", "hi": "IN", "ar": "SA", "vi": "VN",
    "ca": "ES", "sl": "SI", "et": "EE", "ga": "IE", "ms": "MY",
    "fa": "IR", "sr": "RS", "ka": "GE", "kk": "KZ",
}


def _clean_tag(value) -> str:
    return str(value or "").strip().replace("_", "-")


def _guess_locale(lang: Optional[str]) -> str:
    """A full locale for ``lang`` without asking anyone: de → de-DE,
    en → en-US. A tag that already has a region is left alone."""
    tag = _clean_tag(lang)
    if not tag:
        return "en-US"
    if "-" in tag:
        return tag
    code = tag.lower()
    return f"{code}-{_DEFAULT_REGION.get(code, code.upper())}"


def _pick_locale(lang: Optional[str], supported) -> str:
    """The locale to send, chosen from the ones the entity accepts.

    An exact match wins (an entity that lists bare codes gets the bare
    code), then the guessed locale, then the first listed locale of the
    same language — en-GB for ``en`` when an entity offers no en-US.
    With nothing to choose from, the guess.
    """
    guess = _guess_locale(lang)
    # (normalised, as listed) — the match is loose, the answer is sent
    # exactly as the entity spelled it.
    offered = [(_clean_tag(x).lower(), str(x)) for x in supported or []]
    offered = [(norm, raw) for norm, raw in offered if norm]
    if not offered:
        return guess
    by_norm = dict(reversed(offered))
    for candidate in (_clean_tag(lang).lower(), guess.lower()):
        if candidate and candidate in by_norm:
            return by_norm[candidate]
    primary = guess.split("-")[0].lower()
    for norm, raw in offered:
        if norm.split("-")[0] == primary:
            return raw
    return guess


#: The languages each Home Assistant STT entity accepts, by
#: (base URL, entity id): ``(expires_at, languages)``. Backends are built
#: per request, so the cache lives here. A failed lookup is remembered
#: briefly as an empty list, so an unreachable capabilities call is not
#: retried on every utterance.
_HA_LANGUAGES: dict = {}
_HA_LANGUAGES_TTL = 3600.0
_HA_LANGUAGES_RETRY = 60.0


def _pcm_to_wav(pcm: bytes, rate: int = 16000, width: int = 2, channels: int = 1) -> bytes:
    """Wrap raw PCM in a WAV container for upload."""
    num_samples = len(pcm) // width
    data_size = num_samples * width
    buf = io.BytesIO()
    # RIFF header
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    # fmt sub-chunk
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<HHIIHH", 1, channels, rate, rate * channels * width, channels * width, width * 8))
    # data sub-chunk
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm)
    return buf.getvalue()


class OpenAICompatibleBackend:
    """Transcribe audio via an OpenAI-compatible transcriptions endpoint.

    One implementation covers OpenAI (gpt-4o-transcribe), Groq
    (whisper-large-v3-turbo), Mistral/Voxtral and self-hosted
    OpenAI-compatible servers (speaches, LocalAI, …) — they all speak
    multipart POST ``/v1/audio/transcriptions`` with ``file`` + ``model``.
    """

    #: Human-readable engine label used in logs and the A/B shadow column.
    name = "openai"
    #: Whether the endpoint honours the OpenAI ``prompt`` field for
    #: vocabulary biasing. Whisper-family endpoints do; Mistral's
    #: transcription API does not document it, so Voxtral opts out.
    supports_prompt = True

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com",
        language: Optional[str] = None,
        timeout: float = 30.0,
        name: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.language = language
        self.timeout = timeout
        self.prompt = (prompt or "").strip() or None
        #: Breakdown of the most recent :meth:`transcribe` call. The
        #: context builds a fresh backend per transcription, so this
        #: never spans two utterances. Populated even when the request
        #: fails, so a timeout is as diagnosable as a slow success.
        self.last_timing: dict = {}
        self.base_url = (base_url or "https://api.openai.com").rstrip("/")
        # OpenRouter deviates from the OpenAI shape: JSON body with
        # base64 audio instead of a multipart file, model slugs carry a
        # provider prefix (openai/whisper-large-v3-turbo), and the API
        # root lives under /api. Detect it by host so the user can just
        # paste https://openrouter.ai and their key.
        self.is_openrouter = "openrouter.ai" in self.base_url
        if self.is_openrouter and not self.base_url.endswith("/api"):
            self.base_url += "/api"
        if name:
            self.name = name

    def _request_kwargs(self, wav_data: bytes, lang: Optional[str]) -> dict:
        """Build the httpx POST kwargs for this endpoint's request shape."""
        # Normalised here rather than at the call site so the guarantee
        # holds for every caller, not just the one that remembered.
        lang = _normalize_language(lang)
        if self.is_openrouter:
            import base64
            payload: dict = {
                "model": self.model,
                "input_audio": {
                    "data": base64.b64encode(wav_data).decode("ascii"),
                    "format": "wav",
                },
                "temperature": _TEMPERATURE,
            }
            # OpenRouter takes the language hint in the JSON body. It used
            # to be dropped here while the multipart branch honoured it,
            # so the primary engine re-detected the language every time.
            if lang:
                payload["language"] = lang
            return {"json": payload}
        files = {"file": ("audio.wav", wav_data, "audio/wav")}
        # Form fields are strings; httpx would reject a bare float.
        data: dict = {"model": self.model, "temperature": str(_TEMPERATURE)}
        if lang:
            data["language"] = lang
        # Vocabulary biasing: hand the custom terms to whisper-family
        # endpoints so names like "Fehenlichter" are recognised at the
        # source. Skipped where the field isn't documented (Voxtral) —
        # an unknown form field could fail the whole request.
        if self.prompt and self.supports_prompt:
            data["prompt"] = self.prompt
        return {"files": files, "data": data}

    @property
    def label(self) -> str:
        """Engine tag for logs / the shadow column, e.g. ``openai:whisper``."""
        return f"{self.name}:{self.model}"

    async def transcribe(
        self,
        pcm_audio: bytes,
        *,
        rate: int = 16000,
        width: int = 2,
        channels: int = 1,
        language: Optional[str] = None,
    ) -> str:
        """Send audio to the endpoint and return the transcript text.

        Raises :class:`STTBackendError` on any transport/HTTP failure so
        callers can trigger the local fallback. A successful call that
        heard nothing legitimately returns ``""``.
        """
        # `self.language` is the configured fallback: an endpoint that
        # gets no hint picks its own default, and for most of them that
        # is English.
        lang = _normalize_language(language) or _normalize_language(self.language)
        if not lang:
            _LOGGER.warning(
                "%s: no language hint — the endpoint will guess, and most "
                "default to English. Set the STT language in settings.",
                self.label,
            )
        wav_data = _pcm_to_wav(pcm_audio, rate, width, channels)
        self.last_timing = {
            "engine": self.label,
            "sent_bytes": len(wav_data),
            "audio_ms": round(len(pcm_audio) / (rate * width * channels) * 1000, 1),
        }
        t0 = time.monotonic()

        try:
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            async with httpx.AsyncClient(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            ) as client:
                # Sent streaming so the response headers can be timed
                # separately from the body. Upload + queueing + decode all
                # land in TTFB, which is the number that actually moves;
                # a transcript body is a few hundred bytes and should be
                # noise. When it isn't, the problem is the network, not
                # the model — and that distinction is the whole point.
                request = client.build_request(
                    "POST",
                    "/v1/audio/transcriptions",
                    **self._request_kwargs(wav_data, lang),
                )
                resp = await client.send(request, stream=True)
                ttfb_ms = (time.monotonic() - t0) * 1000
                try:
                    await resp.aread()
                finally:
                    await resp.aclose()
                elapsed_ms = (time.monotonic() - t0) * 1000
                self.last_timing.update(
                    ttfb_ms=round(ttfb_ms, 1),
                    body_ms=round(elapsed_ms - ttfb_ms, 1),
                    total_ms=round(elapsed_ms, 1),
                )

                if resp.status_code != 200:
                    _LOGGER.warning(
                        "%s API error: HTTP %d — %s (%.0fms)",
                        self.label, resp.status_code, resp.text[:200], elapsed_ms,
                    )
                    raise STTBackendError(
                        f"{self.label}: HTTP {resp.status_code}"
                    )

                result = resp.json()
                text = result.get("text", "")
                _LOGGER.info(
                    "%s transcript (%.0fms: ttfb %.0f, body %.0f): %r",
                    self.label, elapsed_ms, ttfb_ms, elapsed_ms - ttfb_ms,
                    text[:100],
                )
                return text

        except STTBackendError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Checked before TimeoutException: ConnectTimeout is one, but
            # never reaching the host says something different from a
            # host that is slow to answer.
            elapsed_ms = (time.monotonic() - t0) * 1000
            self.last_timing.update(total_ms=round(elapsed_ms, 1), failed="unreachable")
            _LOGGER.warning("%s unreachable after %.0fms: %s", self.label, elapsed_ms, exc)
            raise STTNetworkError(f"{self.label}: unreachable") from exc
        except httpx.TimeoutException as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000
            self.last_timing.update(total_ms=round(elapsed_ms, 1), failed="timeout")
            _LOGGER.warning("%s timeout after %.0fms", self.label, elapsed_ms)
            raise STTBackendError(f"{self.label}: timeout") from exc
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000
            self.last_timing.update(total_ms=round(elapsed_ms, 1), failed="error")
            _LOGGER.warning(
                "%s request failed (%.0fms): %s", self.label, elapsed_ms, exc
            )
            raise STTBackendError(f"{self.label}: {exc}") from exc


class VoxtralBackend(OpenAICompatibleBackend):
    """Transcribe audio via the Mistral /v1/audio/transcriptions API."""

    name = "voxtral"
    supports_prompt = False  # Mistral doesn't document the prompt field

    def __init__(
        self,
        api_key: str,
        model: str = "voxtral-mini-latest",
        language: Optional[str] = None,
        timeout: float = 30.0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            base_url="https://api.mistral.ai",
            language=language,
            timeout=timeout,
            name=name,
        )


def silence_bytes(seconds: float, *, rate: int, width: int, channels: int) -> bytes:
    """That much digital silence, in whole frames."""
    return bytes(int(max(0.0, seconds) * rate) * width * channels)


async def transcribe_via_wyoming(
    uri: str,
    pcm_audio: bytes,
    *,
    rate: int = 16000,
    width: int = 2,
    channels: int = 1,
    language: Optional[str] = None,
    timeout: float = 20.0,
    tail_silence: float = 0.0,
) -> str:
    """One-shot transcription of buffered audio over a Wyoming socket.

    Used for the local fallback (cloud backend unreachable) and for the
    A/B shadow when the shadow engine is a Wyoming server: open, send
    Transcribe + AudioStart + chunks + AudioStop, wait for the
    Transcript. ``tail_silence`` seconds of silence follow the audio, for
    an engine that decodes in blocks and drops an unfilled last one.
    Raises :class:`STTBackendError` on failure.
    """
    from wyoming.asr import (
        Transcribe,
        Transcript,
        TranscriptChunk,
        TranscriptStop,
    )
    from wyoming.audio import AudioChunk, AudioStart, AudioStop
    from wyoming.client import AsyncClient

    t0 = time.monotonic()
    chunk_bytes = 4096
    audio = pcm_audio + silence_bytes(
        tail_silence, rate=rate, width=width, channels=channels
    )

    async def _run() -> str:
        async with AsyncClient.from_uri(uri) as client:
            await client.write_event(Transcribe(language=language).event())
            await client.write_event(
                AudioStart(rate=rate, width=width, channels=channels).event()
            )
            for i in range(0, len(audio), chunk_bytes):
                await client.write_event(
                    AudioChunk(
                        audio=audio[i:i + chunk_bytes],
                        rate=rate, width=width, channels=channels,
                    ).event()
                )
            await client.write_event(AudioStop().event())
            # Keep the newest transcript rather than the first. A
            # streaming server sends one per firmed-up word, so returning
            # on the first cut every utterance short — "wann Avengers
            # Doomsday rauskomm" instead of "rauskommt?".
            best = ""
            answered = False
            while True:
                try:
                    # Before anything has arrived, wait as long as the
                    # caller allows; afterwards only briefly, for a
                    # longer version of what we already have. "Arrived"
                    # includes an empty Transcript: a closed-vocabulary
                    # server such as speech-to-phrase answers '' for
                    # anything outside its sentences, and waiting for a
                    # non-empty one then sat out the whole timeout.
                    event = await (
                        asyncio.wait_for(
                            client.read_event(), timeout=_WYOMING_FINAL_GRACE
                        )
                        if answered
                        else client.read_event()
                    )
                except asyncio.TimeoutError:
                    break
                if event is None:
                    break
                if TranscriptStop.is_type(event.type):
                    # An explicit end of stream — no need to wait out the
                    # grace period.
                    break
                if TranscriptChunk.is_type(event.type):
                    # Partial by definition in the streaming protocol.
                    continue
                if Transcript.is_type(event.type):
                    answered = True
                    text = Transcript.from_event(event).text or ""
                    if text:
                        best = text
            if not answered:
                raise STTBackendError(
                    f"wyoming {uri}: closed without transcript"
                )
            # An empty Transcript is the server saying it heard nothing —
            # an answer, not a failure. Treating it as an error made a
            # quiet utterance look like an outage.
            return best

    try:
        text = await asyncio.wait_for(_run(), timeout=timeout)
        _LOGGER.info(
            "wyoming one-shot transcript via %s (%.0fms): %r",
            uri, (time.monotonic() - t0) * 1000, text[:100],
        )
        return text
    except STTBackendError:
        raise
    except asyncio.TimeoutError as exc:
        raise STTBackendError(f"wyoming {uri}: timeout") from exc
    except OSError as exc:
        # Refused, name not resolved, no route to host.
        raise STTNetworkError(f"wyoming {uri}: unreachable ({exc})") from exc
    except Exception as exc:
        raise STTBackendError(f"wyoming {uri}: {exc}") from exc


class HomeAssistantSTTBackend:
    """Transcribe through a speech-to-text *entity* inside Home Assistant.

    Home Assistant Cloud's transcription is not a Wyoming service and has
    no public API of its own, so it cannot be reached the way the other
    backends are. It is, however, an ordinary ``stt.*`` entity, and Home
    Assistant exposes every such entity over ``POST /api/stt/{entity_id}``
    — the same endpoint its own web frontend uses.

    That makes any STT entity available to Murdock: Cloud, a Whisper
    add-on, anything an integration provides. The body is the raw PCM
    stream, not a WAV container; the format is declared in the header
    instead.
    """

    name = "ha"
    supports_prompt = False

    def __init__(
        self,
        base_url: str,
        token: str,
        entity_id: str,
        language: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.token = token or ""
        self.entity_id = (entity_id or "").strip()
        self.language = language
        self.timeout = timeout
        self.last_timing: dict = {}

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token and self.entity_id)

    @property
    def label(self) -> str:
        # The service name when one was given, which is what the log and
        # the user recognise; the entity id otherwise.
        custom = self.__dict__.get("name")
        return custom if custom else f"ha:{self.entity_id}"

    def _headers(self, lang: Optional[str], rate: int, width: int,
                 channels: int, *, exact: bool = False) -> dict:
        # Home Assistant wants a full locale here and is strict about the
        # field set — every one of them must be present or it answers 400.
        # transcribe() hands over a locale already matched against the
        # entity's list (exact); anything else is grown into one by
        # guesswork.
        language = lang if exact and lang else _guess_locale(lang)
        return {
            "Authorization": f"Bearer {self.token}",
            "X-Speech-Content": (
                f"format=wav; codec=pcm; sample_rate={rate}; "
                f"bit_rate={width * 8}; channel={channels}; "
                f"language={language}"
            ),
        }

    async def transcribe(
        self,
        pcm_audio: bytes,
        *,
        rate: int = 16000,
        width: int = 2,
        channels: int = 1,
        language: Optional[str] = None,
    ) -> str:
        lang = await self._locale(language or self.language)
        self.last_timing = {
            "engine": self.label,
            "sent_bytes": len(pcm_audio),
            "audio_ms": round(len(pcm_audio) / (rate * width * channels) * 1000, 1),
        }
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout
            ) as client:
                request = client.build_request(
                    "POST",
                    f"/api/stt/{self.entity_id}",
                    headers=self._headers(lang, rate, width, channels, exact=True),
                    content=pcm_audio,
                )
                resp = await client.send(request, stream=True)
                ttfb_ms = (time.monotonic() - t0) * 1000
                try:
                    await resp.aread()
                finally:
                    await resp.aclose()
                elapsed_ms = (time.monotonic() - t0) * 1000
                self.last_timing.update(
                    ttfb_ms=round(ttfb_ms, 1),
                    body_ms=round(elapsed_ms - ttfb_ms, 1),
                    total_ms=round(elapsed_ms, 1),
                )
                if resp.status_code != 200:
                    _LOGGER.warning(
                        "%s API error: HTTP %d — %s (%.0fms)",
                        self.label, resp.status_code, resp.text[:200], elapsed_ms,
                    )
                    raise STTBackendError(
                        f"{self.label}: HTTP {resp.status_code}"
                    )
                data = resp.json()
                # A refusal comes back as 200 with result="error", which
                # is not the same thing as hearing silence.
                if str(data.get("result", "success")).lower() != "success":
                    raise STTBackendError(f"{self.label}: {data.get('result')}")
                text = data.get("text") or ""
                _LOGGER.info(
                    "%s transcript (%.0fms): %r", self.label, elapsed_ms, text[:100]
                )
                return text
        except STTBackendError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            self.last_timing.update(
                total_ms=round((time.monotonic() - t0) * 1000, 1), failed="unreachable"
            )
            raise STTNetworkError(f"{self.label}: unreachable") from exc
        except httpx.TimeoutException as exc:
            self.last_timing.update(
                total_ms=round((time.monotonic() - t0) * 1000, 1), failed="timeout"
            )
            raise STTBackendError(f"{self.label}: timeout") from exc
        except Exception as exc:
            self.last_timing.update(
                total_ms=round((time.monotonic() - t0) * 1000, 1), failed="error"
            )
            raise STTBackendError(f"{self.label}: {exc}") from exc

    async def _locale(self, lang: Optional[str]) -> str:
        """``lang`` as a locale this entity lists.

        Home Assistant Cloud lists only regional tags (en-US, en-GB …) and
        answers anything else with 415, so a bare ``en`` must become one
        of those — not the en-EN a mechanical guess makes of it. The list
        is fetched once and cached; without it, the guess is sent.
        """
        key = (self.base_url, self.entity_id)
        now = time.monotonic()
        hit = _HA_LANGUAGES.get(key)
        if hit is not None and hit[0] > now:
            languages = hit[1]
        else:
            try:
                caps = await asyncio.wait_for(self.capabilities(), timeout=3.0)
                languages = [str(x) for x in (caps.get("languages") or [])]
                _HA_LANGUAGES[key] = (now + _HA_LANGUAGES_TTL, languages)
            except Exception as exc:
                _LOGGER.info(
                    "%s: could not read the supported languages (%s) — "
                    "guessing the locale", self.label, exc,
                )
                languages = []
                _HA_LANGUAGES[key] = (now + _HA_LANGUAGES_RETRY, languages)
        locale = _pick_locale(lang, languages)
        if languages and locale not in languages:
            _LOGGER.warning(
                "%s lists no locale for %r (it offers %s) — sending %s, "
                "which Home Assistant will likely refuse",
                self.label, lang, ", ".join(languages[:8]), locale,
            )
        return locale

    async def capabilities(self) -> dict:
        """What this entity accepts, straight from Home Assistant.

        ``GET /api/stt/{entity}`` answers with the supported languages,
        formats, codecs and rates. Comparing them against what Murdock
        would send turns "it doesn't work" into a specific mismatch —
        Home Assistant otherwise answers an unsupported combination with
        a bare 415 and no explanation.
        """
        if not self.configured:
            raise STTBackendError("Home Assistant URL, token or entity missing")
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout
            ) as client:
                resp = await client.get(
                    f"/api/stt/{self.entity_id}",
                    headers={"Authorization": f"Bearer {self.token}"},
                )
                if resp.status_code == 404:
                    raise STTBackendError(
                        f"no speech-to-text entity {self.entity_id!r} in "
                        "Home Assistant"
                    )
                if resp.status_code != 200:
                    raise STTBackendError(
                        f"{self.label}: HTTP {resp.status_code}"
                    )
                return resp.json()
        except STTBackendError:
            raise
        except Exception as exc:
            raise STTBackendError(f"{self.label}: {exc}") from exc


class WyomingBackend:
    """A Wyoming server used one-shot, with the same face as the others.

    The streaming path in the handler talks to the *main* service's
    Wyoming server directly while the user is still speaking. Fallbacks
    and shadows only ever get the finished buffer, and this wraps
    :func:`transcribe_via_wyoming` so they can treat every kind of
    service alike.
    """

    name = "wyoming"
    supports_prompt = False

    def __init__(
        self,
        uri: str,
        language: Optional[str] = None,
        timeout: float = 20.0,
        name: Optional[str] = None,
        tail_silence: float = 0.0,
    ) -> None:
        self.uri = uri
        self.language = language
        self.timeout = timeout
        self.tail_silence = tail_silence
        if name:
            self.name = name
        self.last_timing: dict = {}

    @property
    def label(self) -> str:
        return self.name

    async def transcribe(
        self,
        pcm_audio: bytes,
        *,
        rate: int = 16000,
        width: int = 2,
        channels: int = 1,
        language: Optional[str] = None,
    ) -> str:
        t0 = time.monotonic()
        self.last_timing = {
            "engine": self.label,
            "audio_ms": round(len(pcm_audio) / (rate * width * channels) * 1000, 1),
        }
        try:
            try:
                return await transcribe_via_wyoming(
                    self.uri, pcm_audio, rate=rate, width=width, channels=channels,
                    language=language or self.language, timeout=self.timeout,
                    tail_silence=self.tail_silence,
                )
            except STTBackendError as exc:
                elapsed = time.monotonic() - t0
                # Only a fast hang-up is worth a second try; a slow one
                # has already spent the time a retry would need.
                if "closed without transcript" not in str(exc) or elapsed > 1.0:
                    raise
                _LOGGER.info(
                    "%s closed without answering after %.0fms — retrying once",
                    self.uri, elapsed * 1000,
                )
                self.last_timing["retried"] = True
                return await transcribe_via_wyoming(
                    self.uri, pcm_audio, rate=rate, width=width, channels=channels,
                    language=language or self.language,
                    timeout=max(1.0, self.timeout - elapsed),
                    tail_silence=self.tail_silence,
                )
        finally:
            self.last_timing["total_ms"] = round((time.monotonic() - t0) * 1000, 1)
