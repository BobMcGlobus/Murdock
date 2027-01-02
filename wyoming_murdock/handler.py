"""Wyoming handler: verify speaker, then forward or block.

Latency-optimised pipeline:

    ┌── Satellite ──┐          ┌── Murdock proxy ──┐          ┌── STT ──┐
    │  AudioStart   │ ───────▶ │  open upstream     │ ───────▶ │          │
    │  AudioChunk … │ ───────▶ │  fwd live + buffer │ ───────▶ │ streaming│
    │  AudioStop    │ ───────▶ │  verify on buffer  │          │  decode  │
    │               │          │  wait for both     │ ◀─────── │          │
    │  Transcript   │ ◀─────── │  gate + respond    │          │          │

We open the upstream connection lazily on the first ``AudioChunk`` and
forward every chunk as it arrives, so the STT engine starts decoding in
parallel with the rest of the satellite's audio and with our own
speaker-verify work. By the time ``AudioStop`` arrives we usually only
wait for the last few chunks of STT output, not the whole pipeline.

If verification ultimately fails we still return an empty transcript to
the satellite (the STT side has wasted some CPU, but no user-visible
effect). The gate decides in *this* order:

    1. Upload shorter than ``min_verify_seconds``              → passthrough
    2. Zero enrolled speakers + passthrough_when_no_speakers   → passthrough
    3. Match                                                   → forward + HA event
    4. No match + not require_match                            → forward + log unknown
    5. No match + require_match                                → empty + log unknown
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from typing import Dict, Optional

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncClient
from wyoming.event import Event
from wyoming.info import Describe
from wyoming.server import AsyncEventHandler

from murdock.core import loop_monitor
from murdock.core.chime import (
    chime_end,
    find_chime,
    silence,
    silenced_seconds,
    speech_in_window,
    window_bytes,
)

from murdock.core.context import AppContext
from murdock.core.extraction import extract_target_speaker
from murdock.core.info_cache import UpstreamInfoCache
from murdock.core.liveness import analyze_pcm as analyze_liveness
from murdock.core.trimming import TRIM_OFF, TRIM_ON, TrimResult, trim
from murdock.core.recognition_log import (
    OUTCOME_BLOCKED_EARLY_REJECT,
    OUTCOME_BLOCKED_EMBED_FAILED,
    OUTCOME_BLOCKED_NO_MATCH,
    OUTCOME_BLOCKED_NO_SPEAKERS,
    OUTCOME_BLOCKED_TV_NOISE,
    OUTCOME_CANCELLED,
    OUTCOME_FALSE_WAKE,
    OUTCOME_NO_SPEECH,
    OUTCOME_BLOCKED_UNCERTAIN,
    OUTCOME_EMPTY,
    OUTCOME_MATCH,
    OUTCOME_PASSTHROUGH_NO_SPEAKERS,
    OUTCOME_PASSTHROUGH_SHORT,
    OUTCOME_TRAINING,
    OUTCOME_UNCERTAIN_FORWARDED,
    OUTCOME_UNKNOWN_FORWARDED,
)

from .endpointer import is_wake_tail
from .wake_training import KIND_VOICE

_LOGGER = logging.getLogger("murdock.wyoming.handler")

# Embedder is not thread-safe when the underlying ORT session is shared,
# so serialise calls across connections.
_MODEL_LOCK = asyncio.Lock()

# When media is playing in the satellite's room, the early-reject margin
# is multiplied by this — background audio is the likely culprit, so the
# reject may get bolder.
_EARLY_REJECT_MEDIA_FACTOR = 0.5

# Dual-transcript mode waits at most this long for the shadow engine
# before answering with the primary transcript alone. Short commands
# transcribe in ~1 s on the supported cloud backends, so this budget is
# generous without ever hanging the pipeline on a dead second provider.
class _ShadowGate:
    """Keeps benchmark shadows out of the way of real requests.

    A shadow may only start while no main request is in flight anywhere
    in the process, and shadows run one at a time. Both are about the
    same resource: a local engine and a second local engine on the same
    machine slow each other down, which would both delay the answer
    somebody is waiting for and falsify the very timings the shadow
    exists to measure.

    The asyncio primitives are recreated when the running loop changes,
    which only happens under tests — a server process has one loop.
    """

    def __init__(self) -> None:
        self._loop = None
        self._active = 0
        self._idle: "Optional[asyncio.Event]" = None
        self._lock: "Optional[asyncio.Lock]" = None

    def _ensure(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._active = 0
            self._idle = asyncio.Event()
            self._idle.set()
            self._lock = asyncio.Lock()

    def acquire_main(self) -> None:
        self._ensure()
        self._active += 1
        self._idle.clear()

    def release_main(self) -> None:
        self._ensure()
        self._active = max(0, self._active - 1)
        if self._active == 0:
            self._idle.set()

    async def run(self, factory):
        """Wait until no main is in flight, then run one shadow."""
        self._ensure()
        async with self._lock:
            await self._idle.wait()
            return await factory()


_SHADOW_GATE = _ShadowGate()

#: How long to keep listening after the first transcript that follows
#: AudioStop.
#:
#: "Final = the first one after AudioStop" was not enough: a streaming
#: recogniser still has the tail of the utterance in its buffer when the
#: audio stops, and carries on emitting progressively longer transcripts
#: afterwards. Taking the first of those cut the end off — "Fahre alle
#: Rollladen der gesam".
#:
#: Only spent on a server that has already shown itself to be streaming,
#: by sending interim results while the audio was still flowing. A
#: one-shot engine never pays it.
_UPSTREAM_FINAL_GRACE = 0.35

#: Below this share of real time a stream counts as degraded and is
#: called out in the log.
_DELIVERY_WARN_PCT = 80.0

#: The silence abort is an irreversible early decision; it is not taken
#: on a stream that is already arriving this far behind real time, where
#: the audio may be patchy and the user is still waiting for a response
#: from the satellite.
_SILENCE_ABORT_MIN_DELIVERY = 0.7

#: How much of a run there has to be before its only speech, right at the
#: start, is put down to the wake word: a command that short is over by then.
_TAIL_PROBE_SECONDS = 2.5

#: To look for a whisper after the chime, the chime is looked for in at least
#: this much of the command. The chime window can be set shorter than the
#: chime is, and what is left of a chime hides the whisper.
_CHIME_SEARCH_SECONDS = 1.0

#: How much of a chime has a pitch, at least. Invented ones came to 0.52 and
#: more, mostly to over 0.9, whispered words to 0.19 at most.
_CHIME_VOICED = 0.35

#: Silero's best guess in a clip from which it is taken to suspect speech,
#: half of what it takes to call it that. Plain noise stays below 0.21.
_SUSPECTED_SPEECH = 0.25


_TEMPLATE_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def render_transcript_template(template: str, values: dict) -> str:
    """Substitute ``{{ var }}`` placeholders in a transcript template.

    Plain variable substitution — NOT Jinja2: no conditions or loops
    (the known/unknown split is handled by picking the right template).
    Unknown placeholders render empty, so a typo can't leak ``{{ foo }}``
    into the text the LLM sees.
    """
    return _TEMPLATE_VAR.sub(lambda m: str(values.get(m.group(1), "")), template)


def early_reject_decision(
    distance: float,
    effective_threshold: float,
    margin: float,
    media_playing: bool,
) -> bool:
    """Decide whether an utterance is catastrophically off-profile.

    Deliberately conservative: the reject bar sits a full ``margin``
    above the (already satellite/speaker-resolved) accept threshold, so
    an enrolled user on a bad day lands between the two and simply runs
    through the normal full verification. Media in the room halves the
    margin.
    """
    if media_playing:
        margin *= _EARLY_REJECT_MEDIA_FACTOR
    return distance >= effective_threshold + margin


class MurdockHandler(AsyncEventHandler):
    """Gatekeeper: forward audio to STT while verifying the speaker."""

    def __init__(
        self,
        info_cache: UpstreamInfoCache,
        context: AppContext,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.info_cache = info_cache
        self.context = context

        # Per-connection state.
        self._audio_buffer = bytearray()
        self._audio_rate = 16000
        self._audio_width = 2
        self._audio_channels = 1
        self._language: Optional[str] = None
        self._responded = False
        self._stream_start: Optional[float] = None
        # How the audio actually arrived: when the first chunk came, the
        # longest silence between two chunks, and how long Murdock itself
        # spent on the slowest one. Together they say whether a stream
        # that ran slower than real time was slow on Home Assistant's side
        # or on ours.
        self._first_chunk_at: Optional[float] = None
        self._last_chunk_at: Optional[float] = None
        self._chunk_count: int = 0
        self._max_gap: float = 0.0
        self._max_handle: float = 0.0
        self._delivery: Optional[dict] = None
        # When HA stopped sending audio. Everything the caller
        # actually waits for happens after this instant, and it
        # was the one stretch Murdock could not account for.
        self._stop_at: Optional[float] = None
        self._gate_ms: Optional[float] = None
        self._answer_ms: Optional[float] = None
        self._session_id = uuid.uuid4().hex[:8]
        self._satellite_id: Optional[str] = None
        # Room/area of the satellite (from the active_satellite signal),
        # used to check whether media is playing in the same room.
        self._satellite_area: Optional[str] = None
        # The Voice Support run this command came from, when Murdock is
        # that app: the satellite, and the wake word audio HA cuts off.
        self._wake_turn = None

        # Upstream streaming state. The transcript future is (re)created at
        # each AudioStart so we never reuse a resolved future across sessions.
        self._upstream_client: Optional[AsyncClient] = None
        self._upstream_open: bool = False
        self._upstream_failed: bool = False
        self._upstream_reader_task: Optional[asyncio.Task] = None
        self._upstream_transcript: Optional[asyncio.Future[str]] = None
        # A streaming recogniser emits interim Transcripts while the
        # user is still talking. Keeping the newest one means a
        # session that ends without a final result falls back to the
        # best partial instead of to nothing.
        self._upstream_interim: str = ""
        self._audio_stop_sent: bool = False
        # Set when the upstream sends a transcript while audio is
        # still flowing — the one reliable sign that it streams.
        self._streaming_upstream: bool = False
        # Set as soon as a cancel phrase is heard — from an interim
        # transcript if possible, so the session dies before the
        # command it was never meant to carry gets acted on.
        self._cancelled: bool = False
        # A wake word that fired with nobody there to talk.
        self._no_speech: bool = False
        self._silence_probed: bool = False
        # Settings the per-chunk path needs, read once per session. Home
        # Assistant sends audio in ~10 ms chunks — a hundred a second —
        # and a database round trip per chunk per setting pushed the
        # handler below real time on a small VM. The satellite then
        # dropped audio it could not hand over, and transcripts came back
        # with holes and missing endings.
        self._buffered_mode: Optional[bool] = None
        self._abort_after_sec: float = 0.0
        self._early_reject_on: bool = False
        self._skip_bytes: int = 0
        # The start of the stream, held back from the upstream STT until
        # the chime window is complete (see _forward_upstream), and what
        # in that window is silenced for the transcription engines.
        self._chime_hold: Optional[bytearray] = None
        # Silence the main service gets after the last word.
        self._tail_silence_sec = 0.0
        self._chime_spans: Optional[list] = None
        # The window as judged: its length, what to silence in it, and where
        # the chime itself is over (see _judge_window).
        self._judged_window: Optional[tuple] = None

        # Streaming-Verify (early cutoff) state.
        self._early_probe_task: Optional[asyncio.Task] = None
        self._early_match: Optional[str] = None  # speaker name if early-matched
        self._early_match_id: Optional[int] = None
        self._early_distance: Optional[float] = None
        self._early_probed: bool = False  # True after first probe attempt

        # Early-reject state (opt-in). Once rejected we stop buffering and
        # forwarding; the empty transcript goes out at stream end.
        self._reject_probe_task: Optional[asyncio.Task] = None
        self._reject_probed: bool = False
        self._early_rejected: bool = False
        self._reject_distance: Optional[float] = None
        self._reject_bar: Optional[float] = None
        self._reject_nearest: Optional[str] = None

        # Main-service outcome, read by the fallback chain.
        self._main_failed: bool = False
        # A remote service failed to connect at all: the internet is
        # probably down, so the chain skips the other remote services.
        self._remote_down: bool = False
        # Conditioned upload audio, prepared once and reused by every
        # fallback that needs it.
        self._prepared_audio: Optional[bytes] = None
        # Requests to fallback services started before the main answered,
        # by service id. Read by the chain and, later, by the shadows, so
        # one request serves all three purposes.
        self._prefetch: Dict[int, asyncio.Task] = {}
        # A main that was overtaken by a fallback, still running so its
        # answer and time can be logged once the utterance is recorded.
        self._late_main: Optional[asyncio.Task] = None
        self._main_result: Optional[dict] = None
        # The session's converted capture, kept for the recognition log.
        self._session_audio: Optional[bytes] = None
        # Whether this session is counted as a main request in flight.
        self._main_slot_held: bool = False

        # Sidecar hint mode: ambiguities pulled out of the transcript,
        # travelling in the recognition event instead (plan §13).
        self._transcript_hints: list = []

        # How long each STT engine took on this utterance, so the A/B
        # comparison in the log covers speed, not just wording.
        self._transcript_ms: Optional[float] = None
        self._transcript_timing: Optional[dict] = None
        self._rescued_by: Optional[str] = None
        # What stand-ins offered and could not be the answer, for the log.
        self._discarded: list = []
        self._stt_prep: Optional[dict] = None

        # Canonicalizations applied to this transcript, for the log.
        self._canonicalizations: list = []

        # Whisper detection result for this utterance (experimental).
        self._whisper: bool = False
        self._whisper_score: Optional[float] = None
        self._voice_style: Optional[str] = None

        # Every enrolled speaker heard in this utterance (from extraction).
        self._speakers: list = []
        # Extraction declined and heard another voice: the clip is mixed.
        self._mixed_clip = False
        # Trimming (another voice cut out of the command): what it found,
        # and whether the command was replaced by the trimmed audio.
        self._trim = None
        self._trimmed = False

    @property
    def upstream_uri(self) -> str:
        """Always read the live value from context so the UI can update
        it without a service restart."""
        return self.context.get_upstream_uri()

    @property
    def _is_voxtral(self) -> bool:
        """True when the active backend is cloud/HTTP (Voxtral or
        OpenAI-compatible) — i.e. buffered transcription instead of the
        streaming Wyoming upstream. Name kept for the many call sites;
        semantics are "is a buffering cloud backend".
        """
        if self._buffered_mode is not None:
            return self._buffered_mode
        return self.context.get_stt_backend() in ("voxtral", "openai", "ha")

    # ------------------------------------------------------------------
    # Wyoming event dispatch
    # ------------------------------------------------------------------

    async def handle_event(self, event: Event) -> bool:
        sid = self._session_id

        if Describe.is_type(event.type):
            info = await self.info_cache.build_info()
            languages = [
                lang
                for asr in info.asr
                for model in asr.models
                for lang in model.languages
            ]
            _LOGGER.debug(
                "[%s] Describe → advertising languages: %s",
                sid, ", ".join(languages) or "(none)",
            )
            await self.write_event(info.event())
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self._language = transcribe.language
            if transcribe.name:
                self._satellite_id = transcribe.name
            _LOGGER.info(
                "[%s] Transcribe from HA — language=%r name=%r",
                sid, transcribe.language, transcribe.name,
            )
            return True

        if AudioStart.is_type(event.type):
            self._reset_session_state()
            start = AudioStart.from_event(event)
            self._audio_rate = start.rate
            self._audio_width = start.width
            self._audio_channels = start.channels
            _LOGGER.info(
                "[%s] ── New audio session (%d Hz, %d-bit, %d ch) ──",
                sid, start.rate, start.width * 8, start.channels,
            )
            return True

        if AudioChunk.is_type(event.type):
            arrived = time.monotonic()
            if self._first_chunk_at is None:
                self._first_chunk_at = arrived
                self._link_wake_turn(event, arrived)
            elif self._last_chunk_at is not None:
                self._max_gap = max(self._max_gap, arrived - self._last_chunk_at)
            self._last_chunk_at = arrived
            self._chunk_count += 1
            try:
                return await self._handle_chunk(event)
            finally:
                self._max_handle = max(self._max_handle, time.monotonic() - arrived)

        if AudioStop.is_type(event.type):
            if not self._responded:
                await self._finish_session()
            return True

        return True

    async def _handle_chunk(self, event: Event) -> bool:
        """Everything one audio chunk sets off, timed by the caller."""
        sid = self._session_id
        # After an early reject the session is decided: stop buffering
        # and forwarding, just drain the stream until AudioStop.
        if self._early_rejected or self._responded:
            return True
        chunk = AudioChunk.from_event(event)
        self._audio_rate = chunk.rate
        self._audio_width = chunk.width
        self._audio_channels = chunk.channels
        self._audio_buffer.extend(chunk.audio)
        if not self._main_slot_held:
            _SHADOW_GATE.acquire_main()
            self._main_slot_held = True
        if self._training_run():
            # A wake word training's recording: the wake run keeps it, and
            # nothing is transcribed, probed or answered.
            return True

        # Lazily open upstream on the first chunk so we know the format.
        # When using Voxtral cloud backend, skip the upstream connection
        # entirely — we'll transcribe the buffered audio on AudioStop.
        if not self._is_voxtral:
            if self._upstream_client is None and not self._upstream_failed:
                await self._open_upstream(chunk.rate, chunk.width, chunk.channels)

            if self._upstream_open:
                await self._forward_upstream(chunk)

        # --- Streaming-Verify: early probe ---
        # After ~1.5 s of 16 kHz/16-bit audio (48000 bytes) we have
        # enough material for a meaningful embedding. Fire off a
        # background probe; if it matches with high confidence the
        # HA events are sent immediately, shaving 2-4 s off the
        # perceived speaker-recognition latency.
        if not self._early_probed and len(self._audio_buffer) >= 48000:
            self._early_probed = True
            speaker_count = len(self.context.speakers.list_speakers())
            if speaker_count > 0:
                snapshot = bytes(self._audio_buffer)
                self._early_probe_task = asyncio.create_task(
                    self._run_early_probe(snapshot)
                )

        # --- Silence abort ---
        # A wake word that fired on its own leaves a stream with no
        # speech in it. Checked once, after the configured window, so
        # the turn can end without inventing a request out of silence.
        abort_after = self._abort_after_sec
        if (
            not self._silence_probed
            and abort_after > 0
            and self._delivery_ratio() >= _SILENCE_ABORT_MIN_DELIVERY
            and self.context.vad is not None
            and len(self._audio_buffer) >= int(abort_after * 16000 * 2)
        ):
            self._silence_probed = True
            await self._probe_for_silence(bytes(self._audio_buffer))

        # --- Early reject (opt-in) ---
        # Fires once there are ~1.5 s of voice AFTER the chime trim,
        # i.e. later than the accept probe — a reject needs more
        # evidence than a confirm. With no speakers enrolled there is
        # nothing to be "far away from", so the probe never arms.
        if (
            not self._reject_probed
            and not self._early_match
            and self._early_reject_on
        ):
            if len(self._audio_buffer) >= self._skip_bytes + 48000:
                self._reject_probed = True
                if len(self.context.speakers.list_speakers()) > 0:
                    snapshot = bytes(self._audio_buffer)
                    self._reject_probe_task = asyncio.create_task(
                        self._run_early_reject(snapshot)
                    )
        return True

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------

    def _delivery_ratio(self) -> float:
        """Audio received so far over wall time since AudioStart, 0..∞."""
        if self._stream_start is None:
            return 1.0
        elapsed = time.monotonic() - self._stream_start
        if elapsed < 0.5:
            return 1.0
        bytes_per_sec = max(1, self._audio_rate * self._audio_width * self._audio_channels)
        return (len(self._audio_buffer) / bytes_per_sec) / elapsed

    def _reset_session_state(self) -> None:
        # Snapshot first: everything below and every chunk of this
        # session reads these instead of the database.
        self._buffered_mode = None
        self._buffered_mode = self.context.get_stt_backend() in ("voxtral", "openai", "ha")
        self._abort_after_sec = self.context.get_silence_abort_sec()
        self._early_reject_on = bool(self.context.get_enable_early_reject())
        self._skip_bytes = window_bytes(self.context.get_skip_leading_seconds())
        self._chime_spans = None
        self._judged_window = None
        self._chime_hold = (
            bytearray()
            if self._skip_bytes > 0
            and self.context.vad is not None
            and not self._buffered_mode
            else None
        )
        self._audio_buffer = bytearray()
        self._responded = False
        self._stream_start = time.monotonic()
        self._first_chunk_at = None
        self._wake_turn = None
        self._last_chunk_at = None
        self._chunk_count = 0
        self._max_gap = 0.0
        self._max_handle = 0.0
        self._delivery = None
        self._upstream_client = None
        self._upstream_open = False
        self._upstream_failed = False
        self._upstream_reader_task = None
        self._early_probe_task = None
        self._early_match = None
        self._early_match_id = None
        self._early_distance = None
        self._early_probed = False
        self._reject_probe_task = None
        self._reject_probed = False
        self._early_rejected = False
        self._reject_distance = None
        self._reject_bar = None
        self._reject_nearest = None
        self._main_failed = False
        self._remote_down = False
        self._prepared_audio = None
        # New containers rather than cleared ones: a finished session's
        # shadows may still hold the old ones.
        self._prefetch = {}
        self._late_main = None
        self._main_result = None
        self._session_audio = None
        if self._main_slot_held:
            # A session that never answered must not keep shadows
            # waiting for ever.
            _SHADOW_GATE.release_main()
            self._main_slot_held = False
        self._transcript_hints = []
        self._transcript_ms = None
        self._transcript_timing = None
        self._stt_prep = None
        self._rescued_by = None
        self._discarded = []
        self._canonicalizations = []
        self._whisper = False
        self._whisper_score = None
        self._voice_style = None
        self._speakers = []
        self._mixed_clip = False
        self._trim = None
        self._trimmed = False
        # Only create an upstream transcript future for Wyoming mode.
        # In Voxtral mode, transcription happens on-demand after AudioStop.
        if not self._is_voxtral:
            loop = asyncio.get_running_loop()
            self._upstream_transcript = loop.create_future()
        else:
            self._upstream_transcript = None

    async def _open_upstream(self, rate: int, width: int, channels: int) -> None:
        """Open the upstream ASR connection and start streaming."""
        sid = self._session_id
        t0 = time.monotonic()
        try:
            client = AsyncClient.from_uri(self.upstream_uri)
            await client.connect()
            await client.write_event(Transcribe(language=self._language).event())
            await client.write_event(
                AudioStart(rate=rate, width=width, channels=channels).event()
            )
            self._upstream_client = client
            self._upstream_open = True
            main = self.context.get_main_service()
            self._tail_silence_sec = main.tail_silence_sec if main else 0.0
            self._upstream_reader_task = asyncio.create_task(
                self._read_upstream_transcript()
            )
            connect_ms = (time.monotonic() - t0) * 1000
            _LOGGER.info(
                "[%s] Upstream opened → %s (%d Hz, lang=%r, %.0fms)",
                sid, self.upstream_uri, rate, self._language, connect_ms,
            )
        except Exception as exc:
            _LOGGER.error(
                "[%s] Could not open upstream %s: %s",
                sid, self.upstream_uri, exc,
            )
            self._upstream_failed = True
            self._upstream_open = False
            if isinstance(exc, OSError):
                main = self.context.get_main_service()
                if main is not None and self.context.is_service_remote(main):
                    self._remote_down = True
            if (
                self._upstream_transcript is not None
                and not self._upstream_transcript.done()
            ):
                self._upstream_transcript.set_result("")

    async def _forward_upstream(self, chunk: AudioChunk) -> None:
        """Pass a chunk on to the upstream STT, the chime window first.

        The first ``skip_leading_seconds`` wait in a hold until the window
        is complete, then go up with the chime silenced. A streaming engine
        starts that much later; a one-shot engine decodes after AudioStop
        anyway, so for it the hold costs nothing.
        """
        hold = self._chime_hold
        if hold is None:
            await self._write_upstream(chunk.audio)
            return
        if (chunk.rate, chunk.width, chunk.channels) != (16000, 2, 1):
            # The window is measured in 16 kHz mono samples; any other
            # stream goes up as it is.
            self._chime_hold = None
            self._chime_spans = []
            await self._write_upstream(bytes(hold) + chunk.audio)
            return
        hold.extend(chunk.audio)
        if len(hold) >= self._skip_bytes:
            await self._release_chime_hold()

    async def _release_chime_hold(self) -> None:
        """Send the held start of the stream upstream, chime silenced."""
        hold = self._chime_hold
        if hold is None:
            return
        self._chime_hold = None
        head = bytes(hold)
        window = head[:self._skip_bytes]
        spans = await self._find_chime(window)
        await self._write_upstream(silence(window, spans) + head[len(window):])

    async def _write_upstream(self, audio: bytes) -> None:
        if not audio or not self._upstream_open or self._upstream_client is None:
            return
        try:
            await self._upstream_client.write_event(
                AudioChunk(
                    audio=audio,
                    rate=self._audio_rate,
                    width=self._audio_width,
                    channels=self._audio_channels,
                ).event()
            )
        except Exception:
            _LOGGER.exception("[%s] Upstream write failed", self._session_id)
            self._upstream_failed = True
            self._upstream_open = False

    async def _send_tail_silence(self) -> None:
        """Silence after the last word, when the main service asks for it.

        A streaming engine decodes in blocks (Kroko: 1.41 s) and never looks
        at a last one that is not full: the end of the command is missing,
        or all of a short one. The silence goes up at once, so nobody waits
        for it.
        """
        from murdock.core.stt_backend import silence_bytes

        tail = silence_bytes(
            self._tail_silence_sec, rate=self._audio_rate,
            width=self._audio_width, channels=self._audio_channels,
        )
        for i in range(0, len(tail), 4096):
            await self._write_upstream(tail[i:i + 4096])

    async def _find_chime(self, window: bytes) -> list:
        """What to silence in the chime window, decided once per session."""
        if self._chime_spans is not None:
            return self._chime_spans
        if not window:
            # Nothing went up the stream (it never opened, or the run was
            # a training); the recording decides later.
            return []
        spans, _ = await self._judge_window(window)
        self._chime_spans = spans
        if spans:
            _LOGGER.info(
                "[%s] Chime window: %.2fs of %.2fs silenced for speech-to-text",
                self._session_id, silenced_seconds(spans), len(window) / 32000,
            )
        return spans

    async def _judge_window(self, window: bytes) -> tuple:
        """What to silence in the chime window for speech-to-text, and where
        the chime itself is over, in bytes. Judged once, and again only if
        more of the window has come in since."""
        if self._judged_window is not None and self._judged_window[0] == len(window):
            return self._judged_window[1:]
        spans: list = []
        over = 0
        vad = self.context.vad
        if vad is not None:
            try:
                spans = await asyncio.to_thread(find_chime, window, vad)
                over = chime_end(window, spans)
                # A first word can be loud and followed by a dip as well. A
                # chime has a pitch, though, and a whisper has none.
                sound = await asyncio.to_thread(
                    self.context.detect_whisper, window[:over]
                )
                if sound is not None and sound.voiced_ratio < _CHIME_VOICED:
                    over = 0
                # The span runs on to the first word Silero hears, over the
                # start of a whispered command. That start is not chime.
                if spans and await self._whispered(window[over:spans[-1][1]]):
                    spans = [(0, over)] if over else []
            except Exception:
                _LOGGER.debug(
                    "[%s] VAD on the chime window failed", self._session_id,
                    exc_info=True,
                )
        self._judged_window = len(window), spans, over
        return spans, over

    def _silence_chime(self, audio_16k: bytes) -> bytes:
        """``audio_16k`` as the transcription engines hear it.

        Only the command as recorded lines up with the chime window; a
        trimmed command has lost everything but the speaker's words.
        """
        if not self._chime_spans or not audio_16k or self._trimmed:
            return audio_16k
        return silence(audio_16k, self._chime_spans)

    async def _stt_copy(self, audio_16k: bytes) -> bytes:
        """The chime-free copy for the transcription engines.

        On the streaming path the window was judged as it went upstream; a
        buffered engine gets the same treatment here, from the recording.
        """
        if audio_16k and not self._trimmed and self._skip_bytes > 0:
            await self._find_chime(audio_16k[:self._skip_bytes])
        return self._silence_chime(audio_16k)

    async def _after_chime(self, audio_16k: bytes) -> bytes:
        """The command from where its chime is over, to look for a whisper in.

        A chime is a loud, clean tone: with it in the audio, a whisper after
        it counts as voiced. It is cut off rather than silenced, because the
        detector takes the quietest part of a clip for the room.
        """
        if not audio_16k or self._trimmed or self._skip_bytes <= 0:
            return audio_16k
        # Not _find_chime: the log shows what that silences as sent.
        window = max(self._skip_bytes, window_bytes(_CHIME_SEARCH_SECONDS))
        _, over = await self._judge_window(audio_16k[:window])
        return audio_16k[over:]

    async def _whispered(self, audio_16k: bytes) -> bool:
        """Whether somebody whispers where Silero hears no speech.

        A loud enough room scores as a whisper too. So either something has
        to stand out from it, or Silero has to suspect speech at least.
        """
        try:
            features = await asyncio.to_thread(self.context.detect_whisper, audio_16k)
            if features is None or not features.is_whisper:
                return False
            if features.stands_out:
                return True
            result = await asyncio.to_thread(self.context.vad.analyze_pcm, audio_16k)
            return result.peak_probability >= _SUSPECTED_SPEECH
        except Exception:
            _LOGGER.debug("[%s] Whisper check failed", self._session_id, exc_info=True)
            return False

    async def _nothing_said(self, audio_16k: bytes) -> bool:
        """Whether a run that ended before the silence probe held no speech.

        The probe looks once, after ``silence_abort_sec``, and a run that
        held only the chime is over in a second. The same rule and floor
        apply here, to the run with its chime silenced. A whisper, which
        Silero barely hears, is never taken for silence.
        """
        vad = self.context.vad
        if (
            not audio_16k
            or vad is None
            or self._silence_probed
            or self._abort_after_sec <= 0
        ):
            return False
        heard = await self._stt_copy(audio_16k)
        try:
            result = await asyncio.to_thread(vad.analyze_pcm, heard)
        except Exception:
            _LOGGER.debug("[%s] Speech check failed", self._session_id, exc_info=True)
            return False
        floor = self.context.get_silence_abort_floor()
        if result.speech_seconds > floor and not self._only_wake_tail(
            result, len(audio_16k) / 32000
        ):
            return False
        if await self._whispered(await self._after_chime(audio_16k)):
            return False
        _LOGGER.info(
            "[%s] NO SPEECH in the whole %.1fs run (%.2fs detected, floor %.2fs)",
            self._session_id, len(audio_16k) / 32000, result.speech_seconds, floor,
        )
        return True

    async def _read_upstream_transcript(self) -> None:
        """Resolve the transcript from upstream, ignoring interim results.

        A *streaming* recogniser sends Transcript events while the user is
        still speaking, each one a little longer than the last. Taking the
        first and hanging up truncated every utterance mid-word — "was ist
        die Hauptstadt von Niedersach" — so a Transcript only counts as
        final once AudioStop has gone upstream. Anything before that is
        kept as the best-so-far and used if the session ends without one.

        A one-shot engine is unaffected: its single Transcript arrives
        after AudioStop and is final by that definition.

        Logs every event type we see from the upstream so that a broken
        STT (wrong model, language mismatch, half-open socket, …) is
        obvious in the Murdock logs instead of manifesting as a silent
        empty transcript.
        """
        sid = self._session_id
        assert self._upstream_client is not None
        fut = self._upstream_transcript
        event_count = 0
        try:
            while True:
                # Once a streaming server has been fed everything, wait
                # only briefly for a longer transcript; a silence means
                # the one in hand was the last.
                waiting_for_better = (
                    self._audio_stop_sent
                    and self._streaming_upstream
                    and bool(self._upstream_interim)
                )
                try:
                    event = await (
                        asyncio.wait_for(
                            self._upstream_client.read_event(),
                            timeout=_UPSTREAM_FINAL_GRACE,
                        )
                        if waiting_for_better
                        else self._upstream_client.read_event()
                    )
                except asyncio.TimeoutError:
                    _LOGGER.info(
                        "[%s] Upstream settled on: %r",
                        sid, self._upstream_interim,
                    )
                    if fut is not None and not fut.done():
                        fut.set_result(self._upstream_interim)
                    return
                event_count += 1
                if event is None:
                    _LOGGER.warning(
                        "[%s] Upstream closed without a final transcript "
                        "(after %d events) — falling back to %r",
                        sid, event_count, self._upstream_interim,
                    )
                    if fut is not None and not fut.done():
                        fut.set_result(self._upstream_interim)
                    return
                # Log every non-Transcript event at DEBUG so --log-level
                # debug shows the full upstream chatter, but keep the
                # Transcript itself on INFO so a normal operator can see
                # the STT output without enabling debug.
                if Transcript.is_type(event.type):
                    transcript = Transcript.from_event(event)
                    text = transcript.text or ""
                    if not self._audio_stop_sent:
                        # Interim: the user is still talking. Remember it
                        # and keep listening for a longer one.
                        if text:
                            self._upstream_interim = text
                            # Sending anything before AudioStop is what
                            # marks this server as streaming.
                            self._streaming_upstream = True
                            if not self._cancelled and                                     self.context.is_cancel_phrase(text):
                                self._cancelled = True
                                _LOGGER.info(
                                    "[%s] CANCEL heard mid-utterance: %r",
                                    sid, text,
                                )
                        _LOGGER.debug(
                            "[%s] Upstream interim transcript: %r", sid, text
                        )
                        continue
                    if text:
                        self._upstream_interim = text
                    if self._streaming_upstream:
                        # This server streams, so a transcript arriving
                        # right after AudioStop is very likely still
                        # growing. Keep the newest and wait briefly for
                        # a longer one.
                        _LOGGER.debug(
                            "[%s] Post-stop transcript (may still grow): %r",
                            sid, text,
                        )
                        continue
                    _LOGGER.info(
                        "[%s] Upstream transcript received: %r", sid, text,
                    )
                    if fut is not None and not fut.done():
                        fut.set_result(text or self._upstream_interim)
                    return
                _LOGGER.debug(
                    "[%s] Upstream event (ignored): %s", sid, event.type
                )
        except asyncio.CancelledError:
            # Normal on session teardown — re-raise so the task status
            # is "cancelled" rather than "exception".
            if fut is not None and not fut.done():
                fut.set_result("")
            raise
        except Exception as exc:
            _LOGGER.exception(
                "[%s] Upstream reader crashed after %d events: %s",
                sid, event_count, exc,
            )
            if fut is not None and not fut.done():
                fut.set_result("")

    async def _close_upstream(self, *, send_stop: bool) -> None:
        """Tear down the upstream connection cleanly."""
        sid = self._session_id
        client = self._upstream_client
        if client is None:
            return
        try:
            if send_stop and self._upstream_open:
                try:
                    await client.write_event(AudioStop().event())
                except Exception:
                    _LOGGER.debug("[%s] Failed to send AudioStop upstream", sid)
        finally:
            try:
                await client.disconnect()
            except Exception:
                pass
            self._upstream_client = None
            self._upstream_open = False

    async def _run_early_probe(self, audio_snapshot: bytes) -> None:
        """Background task: embed a snapshot of the buffer and check for
        a high-confidence match. If found, fire HA events immediately
        so downstream automations can react before AudioStop."""
        sid = self._session_id
        self._resolve_satellite_id()
        try:
            from murdock.core.audio import to_mono_16k_pcm
            audio_16k = to_mono_16k_pcm(
                audio_snapshot, self._audio_rate,
                self._audio_width, self._audio_channels,
            )
            # A plain fixed cut: this probe only publishes early, and the
            # full check in _finish_session decides.
            skip_seconds = self.context.get_skip_leading_seconds()
            if skip_seconds > 0:
                skip_bytes = int(skip_seconds * 16000 * 2)
                skip_bytes -= skip_bytes % 2
                if skip_bytes < len(audio_16k):
                    audio_16k = audio_16k[skip_bytes:]

            threshold = self.context.get_verify_threshold(self._satellite_id)
            verify_kwargs = self._verify_kwargs()

            async with _MODEL_LOCK:
                loop = asyncio.get_running_loop()
                embedding = await loop.run_in_executor(
                    None, self.context.embedder.embed_pcm, audio_16k,
                )
                result = await loop.run_in_executor(
                    None,
                    lambda: self.context.speakers.verify_embedding(
                        embedding, threshold, **verify_kwargs
                    ),
                )

            # Only declare early if clearly under the effective threshold
            # (extra margin against the short-window noise).
            early_threshold = result.threshold * 0.75 if result else 0.0
            margin, uncertain = self._margin_gate_uncertain(result)
            if uncertain:
                # An ambiguous identity must never take the early
                # shortcut — fall through to the full verify on stop.
                _LOGGER.debug(
                    "[%s] Early probe: margin %.4f below gate — no early match",
                    sid, margin,
                )
            elif result is not None and result.is_match and result.distance <= early_threshold:
                self._early_match = result.matched_speaker
                self._early_match_id = result.matched_speaker_id
                self._early_distance = result.distance
                _LOGGER.info(
                    "[%s] EARLY MATCH: %s (d=%.4f, early_th=%.3f)",
                    sid, result.matched_speaker, result.distance, early_threshold,
                )
                # Push all recognition data to HA + MQTT immediately.
                spk = self.context.speakers.get_speaker(result.matched_speaker_id)
                nearest, nearest_d = self._nearest_of(result)
                self.context.publish_recognition(
                    speaker=result.matched_speaker,
                    confidence=self.context.confidence_for(result.distance),
                    satellite_id=self._satellite_id,
                    is_known=True,
                    distance=result.distance,
                    threshold=result.threshold,
                    nearest_speaker=nearest,
                    nearest_distance=nearest_d,
                    margin=margin,
                    role=spk.role if spk else None,
                )
            else:
                _LOGGER.debug(
                    "[%s] Early probe: no confident match (d=%.4f, early_th=%.3f)",
                    sid, result.distance if result else 2.0, early_threshold,
                )
        except asyncio.CancelledError:
            return
        except Exception:
            _LOGGER.debug("[%s] Early probe failed", sid, exc_info=True)

    async def _run_early_reject(self, audio_snapshot: bytes) -> None:
        """Background task: drop the session early when the voice is
        catastrophically far from every enrolled profile.

        The reject bar is ``effective_threshold + margin`` — far above
        the accept threshold, so enrolled users on a bad day fall in the
        gap and proceed to the normal full verification. Media playing in
        the satellite's room (MQTT context) halves the margin. On reject
        we stop forwarding to the STT immediately (CPU/cloud saved, no
        unknown audio leaves the house) and answer instantly at stream
        end; the rejected audio still lands in the unknown postbox so a
        false reject is one click from becoming training data.
        """
        sid = self._session_id
        try:
            from murdock.core.audio import to_mono_16k_pcm
            audio_16k = to_mono_16k_pcm(
                audio_snapshot, self._audio_rate,
                self._audio_width, self._audio_channels,
            )
            whole_16k = audio_16k
            skip_seconds = self.context.get_skip_leading_seconds()
            if skip_seconds > 0:
                skip_bytes = int(skip_seconds * 16000 * 2)
                skip_bytes -= skip_bytes % 2
                if skip_bytes < len(audio_16k):
                    audio_16k = audio_16k[skip_bytes:]
            # Need a meaningful window: ≥1 s of voice after the trim.
            if len(audio_16k) < 16000 * 2:
                return

            self._resolve_satellite_id()
            threshold = self.context.get_verify_threshold(self._satellite_id)
            margin = self.context.get_early_reject_margin()
            media_tighten = await self.context.compute_media_tightening(
                self._satellite_id, self._satellite_area
            )
            verify_kwargs = self._verify_kwargs()

            async with _MODEL_LOCK:
                loop = asyncio.get_running_loop()
                embedding = await loop.run_in_executor(
                    None, self.context.embedder.embed_pcm, audio_16k,
                )
                result = await loop.run_in_executor(
                    None,
                    lambda: self.context.speakers.verify_embedding(
                        embedding, threshold, **verify_kwargs
                    ),
                )

            if result is None or result.is_match or self._early_match:
                return
            if not early_reject_decision(
                result.distance, result.threshold, margin,
                media_playing=media_tighten > 0,
            ):
                _LOGGER.debug(
                    "[%s] Early-reject probe: not far enough (d=%.4f)",
                    sid, result.distance,
                )
                return

            # A whisper is far from every profile by construction — the
            # embedding has no voicing to match against. Rejecting it here
            # would silently kill exactly the utterances the whisper
            # feature exists to notice, so check before dropping.
            whisper_probe = await asyncio.to_thread(
                self.context.detect_whisper, await self._after_chime(whole_16k)
            )
            if whisper_probe is not None:
                self._whisper_score = round(whisper_probe.score, 4)
            if whisper_probe is not None and whisper_probe.is_whisper:
                self._whisper = True
                _LOGGER.info(
                    "[%s] Early reject suppressed: utterance is whispered "
                    "(score=%.2f)", sid, whisper_probe.score,
                )
                return

            bar = result.threshold + (
                margin * _EARLY_REJECT_MEDIA_FACTOR if media_tighten > 0 else margin
            )
            nearest = next(iter(result.all_distances), None)
            self._early_rejected = True
            self._reject_distance = result.distance
            self._reject_bar = bar
            self._reject_nearest = nearest
            _LOGGER.info(
                "[%s] EARLY REJECT: d=%.4f ≥ bar=%.3f (th=%.3f, media=%s) — "
                "stopping STT forward",
                sid, result.distance, bar, result.threshold,
                media_tighten > 0,
            )
            await self._close_upstream(send_stop=False)
            # Capture for training + notify HA right away.
            if self.context.get_unknown_logging():
                try:
                    liveness = await asyncio.to_thread(analyze_liveness, audio_16k)
                    await asyncio.to_thread(
                        self.context.unknown.record,
                        self._session_id,
                        audio_16k,
                        embedding,
                        len(audio_16k) / (16000 * 2),
                        result.distance,
                        nearest,
                        self._satellite_id,
                        float(liveness.score),
                        self._whisper_score,
                    )
                except Exception:
                    _LOGGER.debug("[%s] Early-reject capture failed", sid,
                                  exc_info=True)
            self.context.publish_recognition(
                speaker="unknown",
                confidence=self.context.confidence_for(result.distance),
                satellite_id=self._satellite_id,
                is_known=False,
                distance=result.distance,
                threshold=bar,
                nearest_speaker=nearest,
                nearest_distance=result.distance,
                margin=self._margin_of(result),
                reason="early-reject",
                whisper=self._whisper,
                whisper_score=self._whisper_score,
            voice_style=self._voice_style,
                speakers=self._speakers or None,
            )
        except asyncio.CancelledError:
            return
        except Exception:
            _LOGGER.debug("[%s] Early-reject probe failed", sid, exc_info=True)

    async def _probe_for_silence(self, audio: bytes) -> None:
        """End a session in which nobody has said anything yet.

        Only fires when essentially *no* speech was detected — someone
        drawing breath before speaking must not lose their turn, so the
        floor is the deciding condition and the timer is only the cue to
        look. Nor must someone whispering, whom Silero barely hears.

        This cannot shorten the recording itself: Home Assistant decides
        when to stop sending audio. What it does save is the transcript,
        the conversation agent and the spoken reply, which is the part
        that makes a phantom wake word feel like a malfunction.
        """
        sid = self._session_id
        try:
            from murdock.core.audio import to_mono_16k_pcm
            audio_16k = to_mono_16k_pcm(
                audio, self._audio_rate, self._audio_width, self._audio_channels,
            )
            result = await asyncio.to_thread(
                self.context.vad.analyze_pcm, audio_16k
            )
        except Exception:
            _LOGGER.debug("[%s] Silence probe failed", sid, exc_info=True)
            return
        floor = self.context.get_silence_abort_floor()
        speech = result.speech_seconds
        if self._only_wake_tail(result, len(audio_16k) / 32000):
            speech = 0.0
        if speech > floor:
            _LOGGER.debug(
                "[%s] Silence probe: %.2fs of speech — carrying on",
                sid, speech,
            )
            return
        if await self._whispered(await self._after_chime(audio_16k)):
            _LOGGER.debug("[%s] Silence probe: a whisper — carrying on", sid)
            return
        self._no_speech = True
        _LOGGER.info(
            "[%s] NO SPEECH after %.1fs (%.2fs detected, floor %.2fs) — "
            "dropping the turn",
            sid, len(audio_16k) / (16000 * 2), result.speech_seconds, floor,
        )
        await self._close_upstream(send_stop=False)

    def _only_wake_tail(self, result, seconds: float) -> bool:
        """Whether the only speech so far is the end of the wake word, which
        satellites without wake word audio send as the command's start.

        Not where the wake word came apart from the command, and not early
        on: a run with nothing but a short word in it has ended by then.
        """
        turn = self._wake_turn
        if seconds < _TAIL_PROBE_SECONDS or (turn is not None and turn.wake_audio):
            return False
        return is_wake_tail(result.segments)

    def _needs_final_event(self, result) -> bool:
        """Whether a match must be announced again after the full check.

        The early probe announced the speaker while the user was still
        talking. When the full check agrees, a second identical event
        would fire every event-triggered automation twice, so it only goes
        out when it says something the early one could not: sidecar hints,
        a whisper, a voice style other than normal, more than one enrolled
        voice in the clip, or that the whole command makes the voice sure
        enough for personal notes (or not). A different speaker always does.
        """
        from murdock.core.voice_style import STYLE_NORMAL

        if (
            self._early_match_id is None
            or self._early_match_id != result.matched_speaker_id
        ):
            return True
        return bool(
            self._transcript_hints
            or self._whisper
            or self._voice_style not in (None, STYLE_NORMAL)
            or len(self._speakers or []) > 1
            or self.context.opens_or_closes_memory(
                self._satellite_id, distance=result.distance, threshold=result.threshold,
                margin=self._margin_of(result))
        )

    async def _drop_chime(self, audio_16k: bytes) -> bytes:
        """Remove non-speech from the first ``skip_leading_seconds``.

        The window keeps the satellite's chime out of the embedding. Speech
        inside it stays, because it is transcribed and has to be verified.
        Silero barely hears a whisper, so of a whispered command only the
        chime goes. Without a VAD the window is cut entirely, as before.
        """
        skip_bytes = int(self.context.get_skip_leading_seconds() * 16000) * 2
        if skip_bytes <= 0 or skip_bytes >= len(audio_16k):
            return audio_16k
        head, rest = audio_16k[:skip_bytes], audio_16k[skip_bytes:]
        speech = b""
        if self._whisper and self.context.vad is not None:
            speech, rest = await self._after_chime(audio_16k), b""
        elif self.context.vad is not None:
            try:
                segments = await asyncio.to_thread(
                    speech_in_window, head, self.context.vad
                )
            except Exception:
                _LOGGER.debug("[%s] VAD on the chime window failed", self._session_id, exc_info=True)
                return audio_16k
            speech = b"".join(
                head[int(start * 16000) * 2:int(end * 16000) * 2]
                for start, end in segments
            )
        verify_audio = speech + rest
        if len(verify_audio) < int(self.context.settings.min_verify_seconds * 16000) * 2:
            return audio_16k
        return verify_audio

    async def _maybe_extract(self, verify_audio: bytes) -> bytes:
        """Run adaptive speaker extraction, returning the audio to verify.

        Returns ``verify_audio`` unchanged on the fast-path (single speech
        region), when extraction is disabled, when no speakers are
        enrolled, or when extraction can't confidently improve the clip.
        Never raises — any failure falls back to the original audio.
        """
        sid = self._session_id
        if not self.context.get_enable_extraction():
            return verify_audio
        if self.context.vad is None:
            return verify_audio
        if len(self.context.speakers.list_speakers()) == 0:
            return verify_audio

        ext_threshold = self.context.get_extraction_threshold(self._satellite_id)
        min_region = self.context.get_extraction_min_region_sec()
        try:
            async with _MODEL_LOCK:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: extract_target_speaker(
                        verify_audio,
                        vad=self.context.vad,
                        embedder=self.context.embedder,
                        speakers=self.context.speakers,
                        extraction_threshold=ext_threshold,
                        min_region_sec=min_region,
                    ),
                )
        except Exception:
            _LOGGER.debug("[%s] Extraction failed; using full audio", sid, exc_info=True)
            return verify_audio

        # Extraction already scored every speech region against the
        # enrolled speakers to pick the dominant one, so "who else spoke"
        # comes for free. The gate still follows the dominant speaker.
        self._speakers = list(getattr(result, "speakers", []) or [])
        if len(self._speakers) > 1:
            _LOGGER.info(
                "[%s] Multiple known voices: %s",
                sid,
                ", ".join(
                    f"{e['speaker']} ({e['seconds']:.1f}s)"
                    for e in self._speakers
                ),
            )

        if result.applied:
            _LOGGER.info(
                "[%s] EXTRACTION: %d regions → kept %d for %s "
                "(dropped %.2fs of interfering audio)",
                sid, result.n_regions, result.n_kept,
                result.target_speaker, result.dropped_seconds,
            )
            return result.audio
        if result.declined_minority:
            self._mixed_clip = result.other_voice
            _LOGGER.info(
                "[%s] EXTRACTION declined: regions matched to %s are %.0f%% "
                "of the speech; verifying the whole clip",
                sid, result.target_speaker, result.target_share * 100,
            )
        return verify_audio

    async def _wait_for_upstream_transcript(self, timeout: float = 15.0) -> str:
        """Block until the upstream reader resolves the transcript.

        15 s is well below HA's pipeline STT timeout (~30 s) so on a
        broken upstream we still return SOMETHING to the satellite
        instead of letting the whole pipeline hang.
        """
        sid = self._session_id
        if self._upstream_transcript is None:
            _LOGGER.debug("[%s] No upstream transcript future to await", sid)
            return ""
        t0 = time.monotonic()
        try:
            text = await asyncio.wait_for(
                asyncio.shield(self._upstream_transcript), timeout=timeout
            )
            wait_ms = (time.monotonic() - t0) * 1000
            _LOGGER.info(
                "[%s] Transcript ready after %.0fms: %r", sid, wait_ms, text
            )
            return text
        except asyncio.TimeoutError:
            _LOGGER.warning(
                "[%s] Upstream transcript timeout after %.0fs — falling back "
                "to the last interim %r", sid, timeout, self._upstream_interim,
            )
            return self._upstream_interim

    async def _prepared_upload(self, audio_16k: bytes) -> bytes:
        """The upload copy of the audio, conditioned once per session.

        The speaker embedding was already computed from the untouched
        audio — fbank does its own mean normalisation, and changing the
        level under it would shift every distance.
        """
        if self._prepared_audio is not None:
            return self._prepared_audio
        upload = audio_16k
        if self.context.get_enable_stt_prep():
            from murdock.core.stt_prep import prepare_for_upload

            upload, info = await asyncio.to_thread(
                prepare_for_upload, audio_16k, self.context.vad
            )
            self._stt_prep = info
            if info:
                _LOGGER.info(
                    "[%s] Upload prep: trimmed %.0fms, level %.1f → %.1f dBFS",
                    self._session_id, info["trimmed_ms"],
                    info["level_before_dbfs"], info["level_after_dbfs"],
                )
        self._prepared_audio = upload
        return upload

    async def _call_service(
        self, service, audio_16k: bytes, *, prepared: Optional[bytes],
        language: Optional[str],
    ) -> dict:
        """One request to one service, touching no session state.

        Requests may outlive the session that started them — a slow main
        overtaken by a fallback, a prefetch read later by a shadow — and
        must not write flags into whatever session the handler is serving
        by then. Everything the caller needs comes back in the result.
        """
        from murdock.core.stt_backend import STTBackendError, STTNetworkError
        from murdock.core.stt_services import KIND_WYOMING

        result = {
            "service_id": service.id, "name": service.name, "text": "",
            "ms": 0.0, "error": None, "network": False, "timing": None,
        }
        backend = self.context.build_stt_backend(service)
        if backend is None:
            result["error"] = "not fully configured"
            return result
        audio = audio_16k if service.kind == KIND_WYOMING else (prepared or audio_16k)
        started = time.monotonic()
        try:
            text = await asyncio.wait_for(
                backend.transcribe(
                    audio, rate=16000, width=2, channels=1, language=language,
                ),
                timeout=self.context.service_timeout(service) + 2.0,
            )
            result["text"] = (text or "").strip()
        except STTNetworkError as exc:
            result["error"] = str(exc) or "unreachable"
            result["network"] = True
        except asyncio.TimeoutError:
            result["error"] = "timeout"
        except STTBackendError as exc:
            result["error"] = str(exc) or type(exc).__name__
        except Exception as exc:  # never let one service sink the answer
            _LOGGER.exception("STT service %s crashed", service.name)
            result["error"] = str(exc) or type(exc).__name__
        finally:
            result["ms"] = round((time.monotonic() - started) * 1000, 1)
            result["timing"] = dict(getattr(backend, "last_timing", None) or {}) or None
        return result

    def _start_prefetch(
        self, service, audio_16k: bytes, prepared: Optional[bytes],
        language: Optional[str],
    ) -> None:
        if service.id in self._prefetch:
            return
        self._prefetch[service.id] = asyncio.create_task(
            self._call_service(service, audio_16k, prepared=prepared, language=language)
        )

    def _hedge_candidate(self):
        """The first fallback that could actually answer right now."""
        for service in self.context.get_fallback_services():
            if self.context.is_service_remote(service) and self._remote_down:
                continue
            if self.context.build_stt_backend(service) is None:
                continue
            return service
        return None

    def _take_main(self, main, result: dict, started: float) -> str:
        """Adopt the main's result into the session that is waiting for it."""
        sid = self._session_id
        self._transcript_ms = (time.monotonic() - started) * 1000
        timing = dict(result.get("timing") or {})
        if timing and self._stt_prep:
            timing.update(self._stt_prep)
        self._transcript_timing = timing or None
        self._main_result = {
            "main_engine": main.name, "main_ms": result["ms"],
            "main_error": bool(result["error"]),
        }
        if result["error"]:
            _LOGGER.warning("[%s] Main STT failed: %s", sid, result["error"])
            self._main_failed = True
            if result["network"] and self.context.is_service_remote(main):
                self._remote_down = True
            return ""
        return result["text"]

    async def _main_with_patience(self, audio_16k: bytes) -> str:
        """The main's answer, unless it keeps the user waiting.

        Only for a buffered main — a streaming one has been decoding all
        along and answers the moment the audio stops. When the first
        fallback is local it is asked straight away, in parallel: it is
        free, and usually done long before the main. A remote one is only
        asked once the patience has run out. Whichever way, the user
        waits at most the patience for a slow main, not its full timeout
        plus the fallback after it.
        """
        sid = self._session_id
        main = self.context.get_main_service()
        patience = self.context.get_stt_patience()
        hedge = self._hedge_candidate() if patience > 0 else None
        started = time.monotonic()
        prepared = await self._prepared_upload(audio_16k)
        language = self._language
        if main is None or self.context.build_stt_backend(main) is None:
            _LOGGER.warning(
                "[%s] Main STT service %r is not fully configured",
                sid, main.name if main else None,
            )
            self._main_failed = True
            return ""
        if hedge is not None and not self.context.is_service_remote(hedge):
            self._start_prefetch(hedge, audio_16k, prepared, language)
        main_task = asyncio.create_task(
            self._call_service(main, audio_16k, prepared=prepared, language=language)
        )
        _LOGGER.info(
            "[%s] Transcribing via %s%s…", sid, main.name,
            f" (patience {patience:.1f}s, {hedge.name} standing by)" if hedge else "",
        )
        if hedge is None:
            return self._take_main(main, await main_task, started)

        done, _ = await asyncio.wait({main_task}, timeout=patience)
        if main_task in done:
            return self._take_main(main, main_task.result(), started)

        self._start_prefetch(hedge, audio_16k, prepared, language)
        backup = self._prefetch[hedge.id]
        done, _ = await asyncio.wait(
            {main_task, backup}, return_when=asyncio.FIRST_COMPLETED
        )
        if main_task in done:
            return self._take_main(main, main_task.result(), started)
        answer = backup.result()
        if answer["network"] and self.context.is_service_remote(hedge):
            self._remote_down = True
        text = await self._stand_in_text(hedge, answer["text"])
        if not text:
            # The stand-in has nothing to offer; the main is the only
            # hope left, so give it the rest of its time.
            return self._take_main(main, await main_task, started)
        _LOGGER.info(
            "[%s] %s still busy after %.1fs — answering with %s (%.0fms): %r",
            sid, main.name, patience, hedge.name, answer["ms"], text[:80],
        )
        self._rescued_by = hedge.name
        self._transcript_ms = (time.monotonic() - started) * 1000
        self._main_result = {
            "main_engine": main.name, "main_ms": None, "main_error": False,
            "overtaken": True,
        }
        self._late_main = main_task
        return text

    async def _stand_in_text(self, service, text: str) -> str:
        """A stand-in's text, or "" when it cannot be the answer.

        An engine that takes no language makes English out of a noise or a
        short German command. Asked because the main heard nothing, it would
        put words into the silence, and the agent would answer them.
        """
        if not text:
            return ""
        reason = await asyncio.to_thread(
            self.context.unusable_answer, text, self._language
        )
        if reason is None:
            return text
        entry = {"engine": service.name, "text": text[:200], "reason": reason}
        if entry not in self._discarded:
            self._discarded.append(entry)
        _LOGGER.info(
            "[%s] %s offered %r — not used (%s)", self._session_id, service.name,
            text[:80],
            "no words in it" if reason == "no_words" else "not the pipeline's language",
        )
        return ""

    async def _run_fallback_chain(self, audio_16k: bytes, *, reason: str) -> str:
        """Try the fallback services in order until one answers.

        ``reason`` is ``"error"`` when the main failed and ``"empty"``
        when it heard nothing.

        Once a remote service has failed to connect at all, the internet
        is probably down and the remaining remote services are skipped —
        otherwise each of them would burn its own timeout before the
        chain reached the local service at the end, which is the offline
        fallback by virtue of being last.

        A text that cannot be the answer (:meth:`_stand_in_text`) hands on
        to the next service, too.

        Never raises; returns ``""`` when nothing answered.
        """
        from murdock.core.stt_backend import STTBackendError, STTNetworkError
        from murdock.core.stt_services import KIND_WYOMING

        sid = self._session_id
        for service in self.context.get_fallback_services():
            remote = self.context.is_service_remote(service)
            if remote and self._remote_down:
                _LOGGER.info(
                    "[%s] Skipping remote fallback %s — the internet looks down",
                    sid, service.name,
                )
                continue
            if self.context.build_stt_backend(service) is None:
                _LOGGER.info(
                    "[%s] Fallback %s is not fully configured — skipped",
                    sid, service.name,
                )
                continue
            _LOGGER.info(
                "[%s] Main %s — trying fallback %s", sid,
                "failed" if reason == "error" else "heard nothing", service.name,
            )
            pending = self._prefetch.get(service.id)
            if pending is not None:
                # Asked in parallel with the main already; often done.
                result = await pending
            else:
                prepared = (
                    None if service.kind == KIND_WYOMING
                    else await self._prepared_upload(audio_16k)
                )
                result = await self._call_service(
                    service, audio_16k, prepared=prepared, language=self._language,
                )
            if result["error"]:
                if result["network"]:
                    if remote:
                        self._remote_down = True
                    _LOGGER.warning(
                        "[%s] Fallback %s unreachable: %s", sid, service.name, result["error"]
                    )
                else:
                    _LOGGER.warning(
                        "[%s] Fallback %s failed: %s", sid, service.name, result["error"]
                    )
                continue
            text = await self._stand_in_text(service, result["text"])
            if text:
                self._rescued_by = service.name
                _LOGGER.info(
                    "[%s] Answered by fallback %s: %r", sid, service.name, text[:80]
                )
                return text
            if reason == "error" and not result["text"]:
                # A working service that heard nothing *is* the answer:
                # nobody said anything. Asking further down the chain
                # would only add latency.
                self._rescued_by = service.name
                return ""
        return ""

    async def _primary_transcript(self, audio_16k: bytes) -> str:
        """Obtain the transcript from whichever primary backend is active.

        Records the elapsed time in ``_transcript_ms``. In upstream mode
        this is the *wait* for a stream that has been decoding in
        parallel since the first chunk, so it understates the engine's
        own work — in cloud mode it is the full request.
        """
        started = time.monotonic()
        try:
            # A trimmed command is not what the stream heard: it goes to the
            # main service once more, as a whole.
            if self._is_voxtral or getattr(self, "_trimmed", False):
                return await self._main_with_patience(audio_16k)
            text = await self._wait_for_upstream_transcript()
            if self._upstream_failed:
                self._main_failed = True
            main = self.context.get_main_service()
            if main is not None:
                # For the statistics and the health check. What counts is the
                # wait after the last word, not the decoding along the way.
                answer = self._upstream_transcript
                self._main_result = {
                    "main_engine": main.name,
                    "main_ms": round((time.monotonic() - started) * 1000, 1),
                    "main_error": bool(
                        self._upstream_failed or answer is None or not answer.done()),
                }
            return text
        finally:
            self._transcript_ms = (time.monotonic() - started) * 1000

    def _republish_hints(self, **kwargs) -> None:
        """Re-fire the recognition event once sidecar hints are known.

        Some paths publish before the transcript exists (early match, the
        no-match forward). Rather than delaying the event — automations
        want the speaker as early as possible — the hints are delivered
        by a second event with otherwise identical data. No hints, no
        second event, so the common case still fires exactly once.
        """
        if not self._transcript_hints:
            return
        self.context.publish_recognition(
            satellite_id=self._satellite_id,
            ambiguities=self._transcript_hints,
            **kwargs,
        )

    def _deliver_hints(self, result, label: str) -> str:
        """Pick the transcript rendering and stash hints for the event.

        Ambiguity markers are useful to an LLM and poison to HA's local
        intent matcher, so where they go is a setting (plan §13):
        ``inline`` keeps them in the text, ``sidecar`` moves them into the
        recognition event, ``clean`` drops them. Before any of that,
        hints that resolve against a known entity name are decided rather
        than passed on.
        """
        from murdock.core.transcript_tools import render_hints, resolve_hints

        sid = self._session_id
        mode = self.context.effective_transcript_hint_mode()
        if mode != "inline" and result.hints:
            try:
                known = self.context.get_vocabulary_store().terms()
            except Exception:
                known = []
            result = resolve_hints(result, known)

        if mode == "inline":
            if result.annotated != result.clean:
                _LOGGER.info("[%s] %s: %r", sid, label, result.annotated[:120])
            return result.annotated

        if mode == "sidecar" and result.hints:
            self._transcript_hints = render_hints(result.hints)
            _LOGGER.info(
                "[%s] %s → sidecar: %d hint(s), transcript stays clean: %r",
                sid, label, len(result.hints), result.clean[:120],
            )
        elif result.hints:
            _LOGGER.debug(
                "[%s] %s → %s: %d hint(s) dropped",
                sid, label, mode, len(result.hints),
            )
        elif result.clean != result.annotated:
            _LOGGER.info("[%s] %s: %r", sid, label, result.clean[:120])
        return result.clean

    async def _get_transcript(self, audio_16k: bytes) -> str:
        """Transcript for this utterance, fully post-processed.

        Order matters: the explicit dictionary and the dual-engine merge
        run first (see :meth:`_transcribe_and_correct`), then
        canonicalization maps whatever is left onto real entity names.
        User-written rules therefore always win over a fuzzy match.
        """
        audio_16k = await self._stt_copy(audio_16k)
        transcript = await self._transcribe_and_correct(audio_16k)
        corrected, replacements = await asyncio.to_thread(
            self.context.canonicalize_transcript, transcript
        )
        if replacements:
            self._canonicalizations = [r.as_dict() for r in replacements]
            _LOGGER.info(
                "[%s] Canonicalised %d span(s): %s",
                self._session_id, len(replacements),
                ", ".join(f"{r.original}→{r.replacement}" for r in replacements),
            )
        return corrected

    async def _transcribe_and_correct(self, audio_16k: bytes) -> str:
        """Main transcript, backed by the fallback chain, then corrected.

        * **Fallback chain**: tried when the main failed, and — unless
          switched off — when it heard nothing.
        * **Correction dictionary**: applied afterwards, so a user's
          explicit rule always wins over whatever engine answered.

        Where the resulting ambiguity markers end up is decided by
        :meth:`_deliver_hints`.
        """
        dictionary = self.context.get_dictionary_entries()

        transcript = await self._primary_transcript(audio_16k)
        if audio_16k and self._main_failed:
            transcript = await self._run_fallback_chain(
                audio_16k, reason="error"
            ) or transcript
        elif (
            audio_16k
            and not (transcript or "").strip()
            and self.context.get_fallback_on_empty()
        ):
            transcript = await self._run_fallback_chain(
                audio_16k, reason="empty"
            ) or transcript
        # Second chance at catching a cancellation: a cloud backend or a
        # one-shot engine produces no interim results, so the only place
        # to see the phrase is the finished transcript.
        if not self._cancelled and self.context.is_cancel_phrase(transcript):
            self._cancelled = True
            _LOGGER.info(
                "[%s] CANCEL in the final transcript: %r",
                self._session_id, transcript,
            )
            return ""
        if dictionary and transcript:
            from murdock.core.transcript_tools import (
                apply_correction_dictionary_ex,
            )
            return self._deliver_hints(
                apply_correction_dictionary_ex(transcript, dictionary),
                "Dictionary applied",
            )
        return transcript

    # ------------------------------------------------------------------
    # Gate + verify
    # ------------------------------------------------------------------

    async def _apply_trimming(self, audio_16k: bytes, duration: float) -> tuple[bytes, float]:
        """Cut another voice out of the command (``murdock.core.trimming``).

        Only for a command linked to its wake run, whose endpointer followed
        who spoke against the wake word. "observe" logs what would be cut
        and has the trimmed audio transcribed on the side; "on" replaces the
        command with it. Never raises: any failure keeps the command whole.
        """
        sid = self._session_id
        turn = self._wake_turn
        track = turn.voice if turn is not None else None
        if track is None:
            return audio_16k, duration
        try:
            mode = self.context.get_trimming_mode()
        except Exception:
            mode = TRIM_OFF
        if mode == TRIM_OFF:
            return audio_16k, duration
        try:
            result: TrimResult = await asyncio.to_thread(
                trim, audio_16k, track, turn.voice_offset_seconds
            )
        except Exception:
            _LOGGER.debug("[%s] Trimming failed; keeping the command whole", sid, exc_info=True)
            return audio_16k, duration
        self._trim = result
        if not result.applied:
            _LOGGER.debug("[%s] Trimming: nothing cut (%s)", sid, result.reason)
            return audio_16k, duration
        summary = track.summary()
        _LOGGER.info(
            "[%s] TRIM (%s): %.2fs of another voice and %.2fs of pauses out, "
            "%.2fs of %.2fs kept (windows own %d, unsure %d, other %d)",
            sid, mode, result.cut_other_seconds, result.cut_pause_seconds,
            result.kept_seconds, duration, summary["own"], summary["unsure"],
            summary["other"],
        )
        if mode != TRIM_ON:
            return audio_16k, duration
        self._trimmed = True
        return result.audio, len(result.audio) / (16000 * 2)

    def _link_wake_turn(self, event: Event, arrived: float) -> None:
        """Find the Voice Support run this command came from, at its first
        chunk, while that run is still streaming. Only when Murdock is the
        Voice Support app; nothing changes without one."""
        proxy = getattr(self.context, "wake_proxy", None)
        if proxy is None:
            return
        try:
            from .wake_proxy import WakeTurn

            chunk = AudioChunk.from_event(event)
            plain = (chunk.rate, chunk.width, chunk.channels) == (16000, 2, 1)
            turn = proxy.claim_turn(
                arrived_at=arrived, satellite_id=self._satellite_id,
                head=chunk.audio if plain else b"",
            )
        except Exception:
            _LOGGER.debug("[%s] Linking the wake run failed", self._session_id, exc_info=True)
            return
        if isinstance(turn, WakeTurn):
            self._wake_turn = turn
            _LOGGER.info(
                "[%s] Wake run linked (%s): %s, %s %s, %d ms wake word audio",
                self._session_id, turn.link, turn.satellite_id or "?",
                turn.wake_word or "no wake word", turn.verdict or "",
                len(turn.wake_audio) // 32,
            )

    def _training_run(self) -> Optional[str]:
        """The wake word training this command's run belongs to, if any."""
        turn = self._wake_turn
        return turn.training if turn is not None else None

    def _voice_training(self, session_id: str) -> bool:
        """Whether that training learns a person's voice."""
        store = getattr(getattr(self.context, "wake_proxy", None), "training", None)
        session = store.get(session_id) if store is not None else None
        return session is not None and session.kind == KIND_VOICE

    def _resolve_satellite_id(self) -> None:
        """Fill in the satellite id when HA didn't send one.

        HA's Assist pipeline doesn't pass the originating device to the
        Wyoming STT stage (``Transcribe.name`` arrives as None). Where
        Murdock is the Voice Support app, the run this command came from
        names it; otherwise it is learned from the
        ``murdock/active_satellite`` topic that a small HA automation
        publishes when a satellite starts listening. Only fills when still
        unknown, so a name explicitly sent by a direct Wyoming satellite
        always wins.
        """
        try:
            area = self.context.mqtt.get_active_satellite_area()
        except Exception:
            area = None
        try:
            active = self.context.mqtt.get_active_satellite()
        except Exception:
            active = None
        turn = self._wake_turn
        if not self._satellite_id and turn is not None and turn.satellite_id:
            self._satellite_id = turn.satellite_id
            if active and active != turn.satellite_id:
                _LOGGER.info(
                    "[%s] Satellite from the wake run: %s (MQTT said %s)",
                    self._session_id, turn.satellite_id, active,
                )
        # The room is useful even when HA did send a Wyoming name, so
        # refresh it independently of the id — unless MQTT names another
        # satellite than the run this command came from.
        other = (turn is not None and self._satellite_id == turn.satellite_id
                 and bool(active) and active != self._satellite_id)
        if area and not other:
            self._satellite_area = area
        if self._satellite_id:
            return
        if active:
            self._satellite_id = active
            _LOGGER.info(
                "[%s] Satellite resolved via MQTT: %s (area=%s)",
                self._session_id, active, self._satellite_area,
            )

    def _verify_kwargs(self, tighten: float = 0.0) -> dict:
        """Assemble the optional verify refinements for this session.

        Pulls the per-satellite sub-profile id (when the feature is on and
        the satellite is known) and the adaptive per-speaker thresholds
        (when enabled and fitted). Centralised so the early probe and the
        full verify gate behave identically.
        """
        kwargs: dict = {"tighten": tighten}
        # A whispered utterance is matched against whisper centroids too,
        # for speakers who enrolled whispered samples. The threshold is
        # unchanged — no profile, no match.
        if self._whisper:
            kwargs["whisper"] = True
        try:
            if self._satellite_id and self.context.get_enable_satellite_profiles():
                kwargs["satellite_id"] = self._satellite_id
            if self.context.get_enable_lead_match():
                kwargs["accept_lead"] = True
            if self.context.get_enable_adaptive_thresholds():
                adaptive = self.context.get_adaptive_thresholds()
                if adaptive:
                    kwargs["speaker_thresholds"] = adaptive
                    kwargs["global_threshold"] = self.context.get_verify_threshold()
        except Exception:
            _LOGGER.debug(
                "[%s] verify-kwargs assembly failed", self._session_id,
                exc_info=True,
            )
        return kwargs

    @staticmethod
    def _margin_of(result) -> Optional[float]:
        """Distance gap between the best and second-best speaker.

        None with fewer than two enrolled profiles — the margin gate
        can't say anything then and stays out of the way.
        """
        if not result or len(result.all_distances) < 2:
            return None
        dists = sorted(result.all_distances.values())
        return float(dists[1] - dists[0])

    @staticmethod
    def _nearest_of(result) -> tuple[Optional[str], Optional[float]]:
        """(name, distance) of the nearest profile for the event payload.

        For a match that's the runner-up (feeds the margin gate on the
        consumer side); for a non-match it's the best candidate.
        """
        if not result or not result.all_distances:
            return None, None
        items = sorted(result.all_distances.items(), key=lambda kv: kv[1])
        if result.is_match:
            if len(items) < 2:
                return None, None
            name, dist = items[1]
        else:
            name, dist = items[0]
        return name, float(dist)

    def _margin_gate_uncertain(self, result) -> tuple[Optional[float], bool]:
        """Apply the margin gate: (margin, uncertain).

        A match whose runner-up is closer than the configured minimum
        margin is downgraded to "uncertain" — right absolute distance,
        but two profiles are plausibly the same voice.
        """
        margin = self._margin_of(result)
        if not result or not result.is_match:
            return margin, False
        gate = self.context.get_margin_gate(self._satellite_id)
        if gate > 0 and margin is not None and margin < gate:
            return margin, True
        return margin, False

    async def _finish_session(self) -> None:
        sid = self._session_id
        self._stop_at = time.monotonic()
        self._resolve_satellite_id()
        from murdock.core.audio import to_mono_16k_pcm

        # Cancel any in-flight early probe so it doesn't race with us.
        if self._early_probe_task and not self._early_probe_task.done():
            self._early_probe_task.cancel()

        raw_audio = bytes(self._audio_buffer)
        # Audio received vs. time the stream was open. Far below 1.0 means
        # audio was lost before it got here — the handler (or something
        # upstream) did not keep up with real time.
        bytes_per_sec = max(1, self._audio_rate * self._audio_width * self._audio_channels)
        audio_sec = len(raw_audio) / bytes_per_sec
        stream_sec = max(0.001, time.monotonic() - self._stream_start)
        pct = 100.0 * audio_sec / stream_sec
        loop_lag = loop_monitor.max_lag_since(self._stream_start)
        first_chunk = (
            (self._first_chunk_at - self._stream_start)
            if self._first_chunk_at is not None else None
        )
        self._delivery = {
            "delivery_pct": round(pct, 1),
            "stream_ms": round(stream_sec * 1000, 1),
            "chunks": self._chunk_count,
            "max_gap_ms": round(self._max_gap * 1000, 1),
            "handler_max_ms": round(self._max_handle * 1000, 1),
            "loop_lag_ms": round(loop_lag * 1000, 1),
        }
        if first_chunk is not None:
            self._delivery["first_chunk_ms"] = round(first_chunk * 1000, 1)
        _LOGGER.info(
            "[%s] AudioStop from HA — %.2fs audio in %.2fs stream (%.0f%%), "
            "%d chunks, longest gap %.0fms, slowest chunk %.1fms, "
            "loop lag %.0fms, upstream_open=%s, upstream_failed=%s, early_match=%s",
            sid, audio_sec, stream_sec, pct, self._chunk_count,
            self._max_gap * 1000, self._max_handle * 1000, loop_lag * 1000,
            self._upstream_open, self._upstream_failed, self._early_match,
        )
        if pct < _DELIVERY_WARN_PCT and stream_sec >= 1.5:
            # Which side was slow is the whole question; say it.
            if loop_lag >= 0.25 or self._max_handle >= 0.25:
                culprit = (
                    "Murdock's event loop was blocked — this side is the "
                    "bottleneck"
                )
            else:
                culprit = (
                    "Murdock read every chunk promptly, so the audio "
                    "arrived late — Home Assistant or the satellite's link"
                )
            _LOGGER.warning(
                "[%s] Audio arrived slower than real time (%.0f%% of the "
                "stream's duration) on %s: %s",
                sid, pct, self._satellite_id or "unknown satellite", culprit,
            )

        # Tell upstream that the audio stream is complete (Wyoming path only).
        if not self._is_voxtral:
            # A run shorter than the chime window is still in the hold.
            await self._release_chime_hold()
            if raw_audio:
                await self._send_tail_silence()
            try:
                if self._upstream_open and self._upstream_client is not None:
                    self._audio_stop_sent = True
                    await self._upstream_client.write_event(AudioStop().event())
                    _LOGGER.debug("[%s] AudioStop sent to upstream", sid)
            except Exception as exc:
                _LOGGER.warning(
                    "[%s] Failed to signal AudioStop upstream: %s", sid, exc
                )

        if not raw_audio:
            _LOGGER.info("[%s] Empty audio buffer → empty transcript", sid)
            await self._send_transcript_to_satellite("", label="empty-buffer")
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._record_event(
                outcome=OUTCOME_EMPTY, duration_sec=0.0, transcript=""
            )
            return

        try:
            audio_16k = to_mono_16k_pcm(
                raw_audio,
                self._audio_rate,
                self._audio_width,
                self._audio_channels,
            )
        except ValueError as exc:
            _LOGGER.warning("[%s] Audio normalization failed: %s", sid, exc)
            audio_16k = raw_audio

        # The microphone's own copy, for the recognition log.
        self._session_audio = audio_16k
        duration = len(audio_16k) / (16000 * 2) if audio_16k else 0.0
        _LOGGER.debug("[%s] Audio stop: %.2fs (%d bytes)", sid, duration, len(audio_16k))

        # A wake word training records; the conversation agent must not
        # answer what was said for it, so it gets nothing to answer.
        training = self._training_run()
        if training:
            _LOGGER.info("[%s] TRAINING %s — nothing transcribed", sid, training)
            await self._send_transcript_to_satellite("", label="training")
            self._responded = True
            await self._close_upstream(send_stop=False)
            if self._voice_training(training):
                # Somebody answering questions about themselves: only the
                # training keeps that, until its samples are chosen.
                self._session_audio = b""
            self._record_event(outcome=OUTCOME_TRAINING, duration_sec=duration, transcript="")
            self._log_total_latency("training")
            return

        # The satellite sent its wake word separately, after it had started
        # to listen, and the checks refused it.
        if self._wake_turn is not None and self._wake_turn.refused and not self._cancelled:
            _LOGGER.info("[%s] FALSE WAKE WORD — dropping the turn", sid)
            await self._send_transcript_to_satellite("", label="false-wake")
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._record_event(outcome=OUTCOME_FALSE_WAKE, duration_sec=duration, transcript="")
            self._log_total_latency("false-wake")
            return

        # Early reject already decided this session: STT was cut off
        # mid-stream, so the empty transcript is ready instantly.
        if self._early_rejected:
            await self._send_transcript_to_satellite("", label="block:early-reject")
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._record_event(
                outcome=OUTCOME_BLOCKED_EARLY_REJECT,
                duration_sec=duration,
                matched_speaker=self._reject_nearest,
                distance=self._reject_distance,
                threshold=self._reject_bar,
                transcript="",
            )
            self._log_total_latency("blocked-early-reject")
            return

        # Nobody spoke, or nothing but the chime was heard. Nothing
        # downstream should run: no embedding, no gates, no transcript. An
        # empty result is what tells Home Assistant to drop the turn.
        if (
            not self._no_speech
            and not self._cancelled
            and await self._nothing_said(audio_16k)
        ):
            self._no_speech = True
        if self._no_speech and not self._cancelled:
            _LOGGER.info("[%s] NO SPEECH — dropping the turn", sid)
            await self._send_transcript_to_satellite("", label="no-speech")
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._record_event(
                outcome=OUTCOME_NO_SPEECH,
                duration_sec=duration,
                transcript="",
            )
            self._log_total_latency("no-speech")
            return

        if self._cancelled:
            _LOGGER.info("[%s] CANCELLED by phrase — dropping the turn", sid)
            await self._send_transcript_to_satellite("", label="cancelled")
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._record_event(
                outcome=OUTCOME_CANCELLED,
                duration_sec=duration,
                transcript="",
            )
            self._log_total_latency("cancelled")
            return

        # Another voice out of the command, where the wake run followed who
        # spoke. With trimming on, everything below hears the trimmed audio.
        audio_16k, duration = await self._apply_trimming(audio_16k, duration)

        settings = self.context.settings
        speaker_count = len(self.context.speakers.list_speakers())

        # Whisper detection runs BEFORE the gates on purpose: whispered
        # speech is quiet and spectrally flat, which is exactly what the
        # liveness heuristic rejects as playback. Without checking first,
        # Murdock would discard the very utterances it should notice.
        whisper_features = await asyncio.to_thread(
            self.context.detect_whisper, await self._after_chime(audio_16k)
        )
        if whisper_features is not None:
            # Keep the score even below the bar: "0.55, just under" is the
            # information you need to tune the threshold.
            self._whisper_score = round(whisper_features.score, 4)
            # The level was measured anyway, so the style costs nothing.
            self._voice_style = self.context.classify_voice_style(
                self._satellite_id, whisper_features.rms,
                whispered=whisper_features.is_whisper,
            )
        if whisper_features is not None and whisper_features.is_whisper:
            self._whisper = True
            _LOGGER.info(
                "[%s] WHISPER detected (score=%.2f, voiced=%.2f) — skipping "
                "the liveness gate for this utterance",
                sid, whisper_features.score, whisper_features.voiced_ratio,
            )

        # Gate 1: audio too short — passthrough.
        if duration < settings.min_verify_seconds:
            _LOGGER.info(
                "[%s] SHORT (%.2fs < %.2fs) — passthrough",
                sid, duration, settings.min_verify_seconds,
            )
            # Fire a null-speaker event so downstream state resets: this
            # utterance was never verified (plan §21).
            self.context.publish_recognition(
                speaker="unknown",
                confidence=0.0,
                satellite_id=self._satellite_id,
                is_known=False,
                reason="short",
            )
            await self._passthrough_response(
                reason="short",
                outcome=OUTCOME_PASSTHROUGH_SHORT,
                duration=duration,
                audio_16k=audio_16k,
            )
            return

        # Gate 2: no speakers enrolled.
        if speaker_count == 0:
            # Bootstrap path: with nothing enrolled there's nobody to match
            # against, but we still capture the utterance to the unknown
            # postbox so the user can assign it to a (new) speaker from the
            # UI and train entirely over the voice satellite.
            await self._capture_for_training(audio_16k, duration)
            self.context.publish_recognition(
                speaker="unknown",
                confidence=0.0,
                satellite_id=self._satellite_id,
                is_known=False,
                reason="no-speakers",
            )
            if self.context.get_passthrough_when_empty():
                _LOGGER.info("[%s] NO SPEAKERS — passthrough (opt-in)", sid)
                await self._passthrough_response(
                    reason="no-speakers",
                    outcome=OUTCOME_PASSTHROUGH_NO_SPEAKERS,
                    duration=duration,
                    audio_16k=audio_16k,
                )
                return
            _LOGGER.info(
                "[%s] NO SPEAKERS and passthrough disabled — blocking", sid
            )
            await self._block_response(
                outcome=OUTCOME_BLOCKED_NO_SPEAKERS, duration=duration
            )
            return

        # What is playing in this room right now. Computed once here and
        # reused by the verify gate below — it can reach out to Home
        # Assistant, so doing it twice per utterance was wasteful.
        media_tighten = await self.context.compute_media_tightening(
            self._satellite_id, self._satellite_area
        )

        # Gate 2b: liveness / TV-noise rejection. Skipped for whispers —
        # see above; the two look alike to a spectral heuristic.
        min_liveness = self.context.get_min_liveness_score()
        if min_liveness > 0 and media_tighten > 0:
            # A playing TV is exactly when a marginal liveness score is
            # most likely to *be* the TV, so the bar rises with it.
            boost = self.context.get_liveness_media_boost()
            if boost > 0:
                min_liveness = min(0.99, min_liveness + boost)
                _LOGGER.info(
                    "[%s] Media playing — liveness bar raised to %.3f",
                    sid, min_liveness,
                )
        if min_liveness > 0 and not self._whisper:
            try:
                liveness = await asyncio.to_thread(analyze_liveness, audio_16k)
                _LOGGER.debug(
                    "[%s] Liveness score=%.3f (threshold=%.3f)",
                    sid, liveness.score, min_liveness,
                )
                if liveness.score < min_liveness:
                    _LOGGER.info(
                        "[%s] TV/NOISE detected (liveness=%.3f < %.3f, "
                        "media=%s) — blocking",
                        sid, liveness.score, min_liveness, media_tighten > 0,
                    )
                    self.context.publish_recognition(
                        speaker="tv-noise",
                        confidence=0.0,
                        satellite_id=self._satellite_id,
                        is_known=False,
                    )
                    await self._block_response(
                        outcome=OUTCOME_BLOCKED_TV_NOISE,
                        duration=duration,
                    )
                    self._log_total_latency("blocked-tv-noise")
                    return
            except Exception:
                _LOGGER.debug("[%s] Liveness analysis failed", sid, exc_info=True)

        verify_audio = await self._drop_chime(audio_16k)

        if self._early_match:
            # The early probe saw only the start of the stream; verify the
            # whole utterance.
            _LOGGER.info(
                "[%s] Early match %s (d=%.4f), verifying the full utterance",
                sid, self._early_match, self._early_distance or 0.0,
            )

        # Adaptive extraction: if the clip has multiple speech regions
        # (target + TV / second voice), isolate the dominant enrolled
        # speaker's regions so the embedding below isn't a blend. No-op
        # fast-path for single-region utterances.
        verify_audio = await self._maybe_extract(verify_audio)

        # Gate 3: full embedder + verify (runs in parallel with STT).
        threshold = self.context.get_verify_threshold(self._satellite_id)
        require_match = self.context.get_require_match()
        tighten = media_tighten
        if tighten > 0:
            _LOGGER.debug(
                "[%s] Media playing — tightening threshold by %.3f", sid, tighten,
            )
        verify_kwargs = self._verify_kwargs(tighten=tighten)

        if self._stop_at is not None:
            # Everything up to here — resample, whisper, liveness,
            # extraction, media tightening — before the embedder runs.
            self._gate_ms = (time.monotonic() - self._stop_at) * 1000
        verify_start = time.monotonic()
        embedding: Optional[np.ndarray] = None
        result = None
        async with _MODEL_LOCK:
            loop = asyncio.get_running_loop()
            try:
                embedding = await loop.run_in_executor(
                    None, self.context.embedder.embed_pcm, verify_audio
                )
                result = await loop.run_in_executor(
                    None,
                    lambda: self.context.speakers.verify_embedding(
                        embedding, threshold, **verify_kwargs
                    ),
                )
            except ValueError as exc:
                _LOGGER.info("[%s] Embedding failed: %s", sid, exc)
        verify_ms = (time.monotonic() - verify_start) * 1000

        if result is None:
            _LOGGER.info("[%s] Embedding unavailable — blocking", sid)
            self.context.publish_recognition(
                speaker="unknown",
                confidence=0.0,
                satellite_id=self._satellite_id,
                is_known=False,
                reason="embed-failed",
            )
            await self._block_response(
                outcome=OUTCOME_BLOCKED_EMBED_FAILED,
                duration=duration,
                threshold=threshold,
                verify_ms=verify_ms,
            )
            return

        margin, uncertain = self._margin_gate_uncertain(result)
        weight = self.context.compute_speaker_weight(
            result.distance, result.threshold
        )

        if result.is_match and result.matched_speaker and not uncertain:
            _LOGGER.info(
                "[%s] MATCH: %s (d=%.4f, th=%.3f, verify=%.0fms%s)",
                sid, result.matched_speaker, result.distance,
                result.threshold, verify_ms,
                (", via sat-profile" if result.used_satellite_profile else "")
                + (f", by a lead of {margin:.2f}" if result.by_lead else ""),
            )
            spk = self.context.speakers.get_speaker(result.matched_speaker_id)
            transcript = await self._get_transcript(audio_16k)
            nearest, nearest_d = self._nearest_of(result)
            # Publish BEFORE answering — and wait for it. HA starts the
            # intent stage (where the agent's prompt is built) within a
            # millisecond of receiving the transcript, so a speaker
            # published afterwards can only reach the *next* turn.
            heard = dict(
                speaker=result.matched_speaker,
                satellite_id=self._satellite_id,
                is_known=True,
                distance=result.distance,
                threshold=result.threshold,
                nearest_speaker=nearest,
                nearest_distance=nearest_d,
                margin=margin,
            )
            if self._needs_final_event(result):
                await self.context.publish_recognition_now(
                    **heard,
                    confidence=self.context.confidence_for(result.distance),
                    weight=weight,
                    role=spk.role if spk else None,
                    ambiguities=self._transcript_hints or None,
                    whisper=self._whisper,
                    whisper_score=self._whisper_score,
                    voice_style=self._voice_style,
                    speakers=self._speakers or None,
                )
            else:
                _LOGGER.debug(
                    "[%s] Full check agrees with the early match %s — "
                    "no second event", sid, result.matched_speaker,
                )
                self.context.note_heard(**heard)
            await self._send_transcript_to_satellite(
                self._augment_transcript(
                    transcript, is_known=True, speaker=result.matched_speaker,
                    role=spk.role if spk else None,
                    distance=result.distance, nearest=result.matched_speaker,
                ),
                label=f"match:{result.matched_speaker}",
            )
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._log_total_latency("match")
            event_id = self._record_event(
                outcome=OUTCOME_MATCH,
                duration_sec=duration,
                matched_speaker=result.matched_speaker,
                distance=result.distance,
                threshold=result.threshold,
                verify_ms=verify_ms,
                transcript=transcript,
                weight=weight,
                margin=margin,
            )
            self._spawn_shadow(event_id, audio_16k)
            # Aging / auto-enroll: add fresh embedding if distance is
            # informative (not too close, not borderline).
            await self._maybe_auto_enroll(
                result.matched_speaker_id, result.matched_speaker,
                result.distance, verify_audio, duration,
            )
            return

        # No match — or a match downgraded by the margin gate.
        if uncertain:
            _LOGGER.info(
                "[%s] UNCERTAIN: best=%s d=%.4f th=%.3f but margin=%.4f "
                "below gate (verify=%.0fms)",
                sid, result.matched_speaker, result.distance,
                result.threshold, margin, verify_ms,
            )
            sentinel = "uncertain"
            best_speaker = result.matched_speaker
            best_distance = result.distance
            fwd_outcome = OUTCOME_UNCERTAIN_FORWARDED
            blk_outcome = OUTCOME_BLOCKED_UNCERTAIN
        else:
            _LOGGER.info(
                "[%s] NO MATCH (best=%.4f, th=%.3f, verify=%.0fms, scores=%s)",
                sid, result.distance, result.threshold, verify_ms,
                ", ".join(f"{n}={d:.3f}" for n, d in result.all_distances.items()),
            )
            # An uncertain sample is a near-match of an enrolled voice,
            # not an unknown one — keep it out of the unknown postbox.
            if self.context.get_unknown_logging() and embedding is not None:
                await self._log_unknown(verify_audio, embedding, result, duration)
            sentinel = "unknown"
            best_speaker, best_distance = self._nearest_of(result)
            fwd_outcome = OUTCOME_UNKNOWN_FORWARDED
            blk_outcome = OUTCOME_BLOCKED_NO_MATCH

        self.context.publish_recognition(
            speaker=sentinel,
            confidence=self.context.confidence_for(result.distance),
            satellite_id=self._satellite_id,
            is_known=False,
            distance=result.distance,
            threshold=result.threshold,
            nearest_speaker=best_speaker,
            nearest_distance=best_distance,
            margin=margin,
            uncertain=uncertain,
            reason=sentinel,
            ambiguities=self._transcript_hints or None,
            whisper=self._whisper,
            whisper_score=self._whisper_score,
            voice_style=self._voice_style,
            speakers=self._speakers or None,
        )

        if not require_match:
            _LOGGER.info("[%s] require_match=false → forwarding anyway", sid)
            transcript = await self._get_transcript(audio_16k)
            # The event above went out before the transcript existed, so
            # sidecar hints (if any) need a second, identical event.
            self._republish_hints(
                speaker=sentinel,
                confidence=self.context.confidence_for(result.distance),
                is_known=False,
                distance=result.distance,
                threshold=result.threshold,
                nearest_speaker=best_speaker,
                nearest_distance=best_distance,
                margin=margin,
                uncertain=uncertain,
                reason=sentinel,
            )
            await self._send_transcript_to_satellite(
                self._augment_transcript(
                    transcript, is_known=False,
                    distance=result.distance, nearest=best_speaker,
                ),
                label=f"{sentinel}-forwarded",
            )
            self._responded = True
            await self._close_upstream(send_stop=False)
            self._log_total_latency(f"{sentinel}-forwarded")
            event_id = self._record_event(
                outcome=fwd_outcome,
                duration_sec=duration,
                matched_speaker=best_speaker,
                distance=result.distance,
                threshold=result.threshold,
                verify_ms=verify_ms,
                transcript=transcript,
                weight=weight,
                margin=margin,
            )
            self._spawn_shadow(event_id, audio_16k)
        else:
            await self._block_response(
                outcome=blk_outcome,
                duration=duration,
                distance=result.distance,
                threshold=result.threshold,
                verify_ms=verify_ms,
                matched_speaker=best_speaker,
                weight=weight,
                margin=margin,
            )
            self._log_total_latency("blocked")

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    def _augment_transcript(
        self,
        transcript: str,
        *,
        is_known: bool,
        speaker: Optional[str] = None,
        role: Optional[str] = None,
        distance: Optional[float] = None,
        nearest: Optional[str] = None,
    ) -> str:
        """Wrap the transcript with the recognition context, if enabled.

        Returns the transcript unchanged when the feature is off or the
        chosen template is blank. Injecting the speaker/confidence into
        the transcript (rather than the HA system prompt) guarantees the
        values reach the conversation agent fresh on every utterance —
        the system prompt is cached per conversation, so it can otherwise
        report a stale speaker after a different person talks.
        """
        if not transcript or self.context.get_speaker_context_mode() != "transcript":
            return transcript
        template = (
            self.context.get_transcript_template_known() if is_known
            else self.context.get_transcript_template_unknown()
        )
        if not template.strip():
            return transcript
        conf = (
            self.context.confidence_for(distance) if distance is not None else 0.0
        )
        values = {
            "transcript": transcript,
            "tts": transcript,
            "speaker": speaker or "",
            "role": role or "",
            "confidence": f"{conf * 100:.1f}",
            "distance": f"{distance:.4f}" if distance is not None else "",
            "nearest": nearest or "",
            "satellite": self._satellite_id or "",
        }
        try:
            return render_transcript_template(template, values)
        except Exception:
            _LOGGER.debug(
                "[%s] Transcript template render failed; sending raw",
                self._session_id, exc_info=True,
            )
            return transcript

    async def _send_transcript_to_satellite(
        self, text: str, *, label: str
    ) -> None:
        """Single choke-point for every Transcript we send back to HA.

        Centralising it means we always log (a) what we're sending and
        (b) whether the write to the satellite socket succeeded. When a
        user reports "HA didn't get anything" the logs immediately tell
        us whether the bug is upstream or satellite-side.
        """
        sid = self._session_id
        if self._stop_at is not None and self._answer_ms is None:
            self._answer_ms = (time.monotonic() - self._stop_at) * 1000
        if self._main_slot_held:
            # The answer is on its way; shadows may use the machine now.
            _SHADOW_GATE.release_main()
            self._main_slot_held = False
        try:
            await self.write_event(Transcript(text=text).event())
            _LOGGER.info(
                "[%s] → satellite Transcript (%s) after %.0fms since "
                "AudioStop (gate %.0fms): %r",
                sid, label, self._answer_ms or 0.0, self._gate_ms or 0.0, text,
            )
        except Exception as exc:
            _LOGGER.error(
                "[%s] Transcript %r could not be delivered — Home Assistant "
                "had already closed the connection, %.0fms after AudioStop "
                "(%s: %s). Nothing reached the user; a faster main service "
                "or a shorter patience would have answered in time.",
                sid, text, self._answer_ms or 0.0, type(exc).__name__, exc,
            )

    async def _passthrough_response(
        self,
        *,
        reason: str,
        outcome: str,
        duration: float,
        audio_16k: Optional[bytes] = None,
    ) -> None:
        """Forward upstream transcript back to the satellite unchanged."""
        transcript = await self._get_transcript(audio_16k or bytes(self._audio_buffer))
        await self._send_transcript_to_satellite(
            transcript, label=f"passthrough:{reason}"
        )
        self._responded = True
        await self._close_upstream(send_stop=False)
        self._log_total_latency(f"passthrough:{reason}")
        event_id = self._record_event(
            outcome=outcome, duration_sec=duration, transcript=transcript
        )
        self._spawn_shadow(event_id, audio_16k or b"")

    async def _block_response(
        self,
        *,
        outcome: str = OUTCOME_BLOCKED_NO_MATCH,
        duration: float = 0.0,
        matched_speaker: Optional[str] = None,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        verify_ms: Optional[float] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
    ) -> None:
        """Return an empty transcript and drop the upstream stream."""
        await self._send_transcript_to_satellite("", label=f"block:{outcome}")
        self._responded = True
        await self._close_upstream(send_stop=False)
        self._record_event(
            outcome=outcome,
            duration_sec=duration,
            matched_speaker=matched_speaker,
            distance=distance,
            threshold=threshold,
            verify_ms=verify_ms,
            transcript="",
            weight=weight,
            margin=margin,
        )

    async def _maybe_auto_enroll(
        self,
        speaker_id: Optional[int],
        speaker_name: Optional[str],
        distance: Optional[float],
        verify_audio: bytes,
        duration: float,
    ) -> None:
        """Conditionally auto-enroll a fresh embedding on match.

        Only fires when auto_enroll is enabled AND the distance is
        informative (between ``auto_enroll_min_distance`` and threshold).
        Very close matches (d < min) mean the profile is already good;
        adding them just wastes DB space. Skipped when extraction declined
        and heard another voice, because the clip is mixed. Skipped for a
        whisper, because what is learned here joins the normal voiceprint.
        """
        if not self.context.get_auto_enroll() or self._mixed_clip or self._whisper:
            return
        if speaker_id is None or distance is None:
            return
        min_d = self.context.settings.auto_enroll_min_distance
        threshold = self.context.get_verify_threshold(self._satellite_id)
        if distance < min_d or distance > threshold:
            return
        sid = self._session_id
        try:
            async with _MODEL_LOCK:
                loop = asyncio.get_running_loop()
                embedding = await loop.run_in_executor(
                    None, self.context.embedder.embed_pcm, verify_audio,
                )
            learned = await asyncio.to_thread(
                self.context.speakers.auto_enroll_embedding,
                speaker_id,
                embedding,
                verify_audio,
                duration,
                self.context.settings.auto_enroll_max_samples,
                self._satellite_id,
            )
            if learned:
                _LOGGER.info(
                    "[%s] Auto-enrolled for %s (d=%.4f, min=%.3f)",
                    sid, speaker_name, distance, min_d,
                )
            else:
                _LOGGER.info(
                    "[%s] Not learned from: %s has better samples of this satellite",
                    sid, speaker_name,
                )
        except Exception:
            _LOGGER.debug(
                "[%s] Auto-enroll failed for %s", sid, speaker_name,
                exc_info=True,
            )


    def _record_event(
        self,
        *,
        outcome: str,
        duration_sec: float,
        matched_speaker: Optional[str] = None,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        verify_ms: Optional[float] = None,
        transcript: Optional[str] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
    ) -> int:
        """Persist a recognition audit row. Never raises. Returns the row
        id (0 on failure) so the A/B shadow can attach its transcript
        later."""
        try:
            event_id = self.context.recognition.record(
                session_id=self._session_id,
                satellite_id=self._satellite_id,
                duration_sec=duration_sec,
                outcome=outcome,
                matched_speaker=matched_speaker,
                distance=distance,
                threshold=threshold,
                verify_ms=verify_ms,
                transcript=transcript,
                weight=weight,
                margin=margin,
                transcript_ms=self._transcript_ms,
                transcript_timing=self._timing_with_rescue(),
                whisper=self._whisper,
                whisper_score=self._whisper_score,
                speakers=self._speakers or None,
            )
            # Every logged utterance keeps its audio, blocked ones very
            # much included: "why was this thrown away" is answered by
            # listening to it, not by reading the verdict again. Never at
            # the audit row's expense, though — that row matters more.
            try:
                self._store_event_audio(event_id)
            except Exception:
                _LOGGER.debug(
                    "[%s] Keeping the audio failed", self._session_id,
                    exc_info=True,
                )
            return event_id
        except Exception:
            # Loud on purpose: a swallowed failure here looks exactly like
            # "nothing is happening", which is how a bad keyword argument
            # once emptied the whole recognition log unnoticed.
            _LOGGER.warning(
                "[%s] Failed to record audit row — the recognition log will "
                "be missing this utterance", self._session_id, exc_info=True,
            )
            return 0

    def _spawn_shadow(self, event_id: int, audio_16k: bytes) -> None:
        """Queue every shadow service for this utterance.

        Called once the answer has gone back. Everything the run needs is
        captured here, because by the time a queued shadow starts this
        handler may already be serving the next utterance — reading
        session state then would mix two conversations.
        """
        if not event_id:
            return
        if self._late_main is not None:
            asyncio.create_task(self._log_late_main(event_id, self._late_main))
            self._late_main = None
        self._spawn_trim_comparison(event_id)
        audio_16k = self._silence_chime(audio_16k)
        if not audio_16k:
            return
        shadows = self.context.get_shadow_services()
        if not shadows:
            return
        asyncio.create_task(self._run_shadows(
            event_id, audio_16k, self._prepared_audio, self._language,
            self._session_id, shadows, prefetched=dict(self._prefetch),
        ))

    def _spawn_trim_comparison(self, event_id: int) -> None:
        """The other reading of a trimmed command, next to the answer in the
        recognition log: with trimming observed, the main service on the
        trimmed audio; with it on, what the stream made of the whole command.
        """
        result = getattr(self, "_trim", None)
        if not event_id or result is None or not result.applied:
            return
        main = self.context.get_main_service()
        if main is None:
            return
        log = self.context.recognition
        sid, language, audio = self._session_id, self._language, result.audio
        if self._trimmed:
            whole = self._upstream_transcript
            if whole is None:
                return

            async def _whole() -> None:
                # The stream heard everything and was told it had ended
                # before the trimmed request went out; it is usually done.
                try:
                    text = await asyncio.wait_for(asyncio.shield(whole), timeout=3.0)
                except Exception:
                    return
                if not text:
                    return
                _LOGGER.info("[%s] TRIM (on): the whole command read %r", sid, text)
                await asyncio.to_thread(
                    log.add_shadow_result, event_id, service_id=None,
                    engine=f"{main.name} (whole)", transcript=text, ms=None,
                )

            asyncio.create_task(_whole())
            return
        prep = self.context.get_enable_stt_prep()
        vad = self.context.vad

        async def _call():
            prepared = None
            if prep:
                from murdock.core.stt_prep import prepare_for_upload

                prepared, _ = await asyncio.to_thread(prepare_for_upload, audio, vad)
            return await self._call_service(main, audio, prepared=prepared, language=language)

        async def _observe() -> None:
            try:
                answer = await _SHADOW_GATE.run(_call)
            except Exception:
                _LOGGER.debug("[%s] Trimmed comparison failed", sid, exc_info=True)
                return
            _LOGGER.info(
                "[%s] TRIM (observe): %s on the trimmed audio (%.0fms): %s",
                sid, main.name, answer["ms"],
                f"error {answer['error']}" if answer["error"] else repr(answer["text"]),
            )
            await asyncio.to_thread(
                log.add_shadow_result, event_id, service_id=None,
                engine=f"{main.name} (trimmed)", transcript=answer["text"],
                ms=answer["ms"], error=answer["error"],
            )

        asyncio.create_task(_observe())

    async def _log_late_main(self, event_id: int, task: asyncio.Task) -> None:
        """Record what an overtaken main eventually said, and when.

        Without it the main's slow tail would vanish from its own
        statistics exactly in the cases that made it slow.
        """
        try:
            result = await task
        except Exception:
            return
        await asyncio.to_thread(
            self.context.recognition.add_shadow_result,
            event_id,
            service_id=result["service_id"],
            engine=result["name"],
            transcript=result["text"],
            ms=result["ms"],
            error=result["error"],
        )

    def _store_event_audio(self, event_id: int) -> None:
        """Keep this utterance's recordings for the log, off the loop.

        Two copies where they differ: what the microphone sent, and the
        conditioned copy that went to the service. When a transcript and
        the audio disagree, that difference is the first thing worth
        hearing.
        """
        mic = self._session_audio
        if not mic:
            return
        try:
            if not self.context.get_enable_event_audio():
                return
            keep = self.context.get_event_audio_keep()
        except Exception:
            return
        if keep <= 0:
            return
        # What the engines heard: conditioned for a cloud service, and
        # with the chime silenced for every one of them.
        upload = self._prepared_audio or self._silence_chime(mic)
        trim_result = getattr(self, "_trim", None)
        trimmed = trim_result.audio if trim_result is not None and trim_result.applied else None
        log = self.context.recognition

        async def _store() -> None:
            await asyncio.to_thread(
                log.store_audio, event_id, "mic", mic, keep_events=keep
            )
            if upload and upload != mic:
                await asyncio.to_thread(
                    log.store_audio, event_id, "upload", upload, keep_events=keep
                )
            if trimmed and trimmed != upload:
                await asyncio.to_thread(
                    log.store_audio, event_id, "trimmed", trimmed, keep_events=keep
                )

        asyncio.create_task(_store())

    async def _run_shadows(
        self, event_id: int, audio_16k: bytes, prepared: Optional[bytes],
        language: Optional[str], sid: str, shadows: list,
        prefetched: Optional[dict] = None,
    ) -> None:
        """Transcribe with each shadow in turn and log every result.

        Uses only the arguments and the shared context, never the
        handler's per-session attributes. Each service's time is measured
        around its own request, not around its wait at the gate.
        """
        from murdock.core.stt_backend import STTBackendError
        from murdock.core.stt_services import KIND_WYOMING

        log = self.context.recognition

        async def _record(**kw) -> None:
            # Off the loop: this runs while the next utterance may already
            # be streaming in.
            await asyncio.to_thread(log.add_shadow_result, event_id, **kw)

        for service in shadows:
            already = (prefetched or {}).get(service.id)
            if already is not None:
                # Asked during the answer already — as a stand-in for a
                # slow main. Asking again would only measure it twice.
                try:
                    result = await already
                except Exception:
                    result = None
                if result is not None:
                    _LOGGER.info(
                        "[%s] Shadow %s (%.0fms, reused): %r", sid, service.name,
                        result["ms"],
                        (result["error"] and f"⚠ {result['error']}") or result["text"][:80],
                    )
                    await _record(
                        service_id=service.id, engine=service.name,
                        transcript=result["text"], ms=result["ms"],
                        error=result["error"],
                    )
                    continue
            backend = self.context.build_stt_backend(service)
            if backend is None:
                await _record(
                    service_id=service.id, engine=service.name,
                    transcript="", ms=None, error="not configured",
                )
                continue
            if service.kind == KIND_WYOMING:
                audio = audio_16k
            else:
                if prepared is None and self.context.get_enable_stt_prep():
                    from murdock.core.stt_prep import prepare_for_upload

                    prepared, _ = await asyncio.to_thread(
                        prepare_for_upload, audio_16k, self.context.vad
                    )
                audio = prepared if prepared is not None else audio_16k

            async def _one(backend=backend, audio=audio, service=service):
                started = time.monotonic()
                try:
                    text = await asyncio.wait_for(
                        backend.transcribe(
                            audio, rate=16000, width=2, channels=1,
                            language=language,
                        ),
                        timeout=self.context.service_timeout(service) + 2.0,
                    )
                    return text or "", None, (time.monotonic() - started) * 1000
                except asyncio.TimeoutError:
                    return "", "timeout", (time.monotonic() - started) * 1000
                except STTBackendError as exc:
                    return "", str(exc), (time.monotonic() - started) * 1000
                except Exception as exc:
                    _LOGGER.debug("[%s] Shadow %s crashed", sid, service.name, exc_info=True)
                    return "", f"crashed: {exc}", (time.monotonic() - started) * 1000

            try:
                text, error, ms = await _SHADOW_GATE.run(_one)
            except Exception:
                _LOGGER.debug("[%s] Shadow gate failed", sid, exc_info=True)
                continue
            _LOGGER.info(
                "[%s] Shadow %s (%.0fms): %r", sid, service.name, ms,
                (error and f"⚠ {error}") or text[:80],
            )
            await _record(
                service_id=service.id, engine=service.name,
                transcript=text, ms=ms, error=error,
            )

    def _timing_with_rescue(self) -> Optional[dict]:
        """The request breakdown, plus what happened around it.

        ``answer_ms`` is the number a user actually feels: from Home
        Assistant's last audio chunk to the transcript going back. The
        engine's own figure only covers the request, so a gap between
        the two used to be invisible — and unexplainable.
        """
        timing = dict(self._transcript_timing or {})
        if getattr(self, "_delivery", None):
            timing.update(self._delivery)
        if getattr(self, "_main_result", None):
            timing.update(self._main_result)
        if self._rescued_by:
            timing["rescued_by"] = self._rescued_by
        if getattr(self, "_discarded", None):
            timing["discarded"] = list(self._discarded)
        if self._gate_ms is not None:
            timing["gate_ms"] = round(self._gate_ms, 1)
        if self._answer_ms is not None:
            timing["answer_ms"] = round(self._answer_ms, 1)
        trimmed = getattr(self, "_trim", None)
        if trimmed is not None and trimmed.applied:
            timing["trim_other_ms"] = round(trimmed.cut_other_seconds * 1000)
            timing["trim_pause_ms"] = round(trimmed.cut_pause_seconds * 1000)
            timing["trim_applied"] = bool(getattr(self, "_trimmed", False))
        return timing or None

    async def _capture_for_training(self, audio_16k: bytes, duration: float) -> None:
        """Log an utterance to the unknown postbox so it can be assigned to
        a speaker from the UI.

        Used to bootstrap training over the voice satellite when no speakers
        are enrolled yet: every spoken utterance becomes assignable material,
        so the user can build a profile without the browser microphone or a
        file upload. Gated on the unknown-logging setting; never raises.
        """
        if not self.context.get_unknown_logging():
            return
        sid = self._session_id
        try:
            async with _MODEL_LOCK:
                loop = asyncio.get_running_loop()
                embedding = await loop.run_in_executor(
                    None, self.context.embedder.embed_pcm, audio_16k
                )
            try:
                liveness = await asyncio.to_thread(analyze_liveness, audio_16k)
                liveness_score = float(liveness.score)
            except Exception:
                liveness_score = None
            await asyncio.to_thread(
                self.context.unknown.record,
                self._session_id,
                audio_16k,
                embedding,
                duration,
                2.0,    # best_distance — nothing enrolled to compare against
                None,   # best_speaker
                self._satellite_id,
                liveness_score,
                self._whisper_score,
            )
            _LOGGER.info(
                "[%s] Captured utterance for training (no enrolled speakers)", sid
            )
        except Exception:
            _LOGGER.debug("[%s] Training capture failed", sid, exc_info=True)

    async def _log_unknown(
        self,
        audio_16k: bytes,
        embedding: np.ndarray,
        result,
        duration: float,
    ) -> None:
        sid = self._session_id
        try:
            liveness = await asyncio.to_thread(analyze_liveness, audio_16k)
            best_speaker = None
            if result.all_distances:
                best_speaker = next(iter(result.all_distances))
            await asyncio.to_thread(
                self.context.unknown.record,
                self._session_id,
                audio_16k,
                embedding,
                duration,
                result.distance,
                best_speaker,
                self._satellite_id,
                float(liveness.score),
                self._whisper_score,
            )
        except Exception:
            _LOGGER.exception("[%s] Failed to log unknown sample", sid)

    def _log_total_latency(self, outcome: str) -> None:
        if self._stream_start is None:
            return
        total_ms = (time.monotonic() - self._stream_start) * 1000
        _LOGGER.info(
            "[%s] session done (%s) — wall=%.0fms", self._session_id, outcome, total_ms
        )

    async def run(self) -> None:
        """Serve one connection, treating a hang-up as an event, not a crash.

        When Home Assistant gives up on a slow answer it closes the
        socket; the next read or write then raises. Left alone that
        surfaced as "Task exception was never retrieved" with a bare
        BrokenPipeError — say instead when it happened relative to the
        utterance.
        """
        try:
            await super().run()
        except (ConnectionError, asyncio.IncompleteReadError) as exc:
            since_stop = (
                f"{(time.monotonic() - self._stop_at) * 1000:.0f}ms after AudioStop"
                if self._stop_at is not None else "before AudioStop"
            )
            _LOGGER.warning(
                "[%s] Home Assistant closed the connection %s (%s)",
                self._session_id, since_stop, type(exc).__name__,
            )

    async def disconnect(self) -> None:
        """Wyoming server hook — clean up upstream connection on client close."""
        if self._main_slot_held:
            _SHADOW_GATE.release_main()
            self._main_slot_held = False
        try:
            await self._close_upstream(send_stop=False)
        except Exception:
            pass
        for task in (
            self._upstream_reader_task,
            self._early_probe_task,
            self._reject_probe_task,
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
