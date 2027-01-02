"""Shared runtime context: stores, embedder, VAD, and HA client.

Both the Wyoming proxy and the FastAPI web UI import from this module so
that they share a single database connection and set of models.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional

from ..config import Settings, get_settings
from .calibration import Calibrator, calibrator_from_pairs
from .db import get_setting, open_db, set_setting
from .embeddings import CAMPPlusEmbedder
from .ha_integration import HomeAssistantClient
from .mqtt_integration import MQTTClient
from .quiet import QuietSatellites
from .recognition_log import RecognitionLog
from .speaker_store import SpeakerStore
from .unknown_store import UnknownStore
from .vad import SileroVAD

if TYPE_CHECKING:
    from .info_cache import UpstreamInfoCache


def _normalize_wyoming_uri(value: str) -> str:
    """Accept sloppy inputs and turn them into valid Wyoming URIs.

    Users routinely forget the ``tcp://`` prefix and just paste a bare
    ``host:port`` from their router or a docker-compose file. Silently
    adding the scheme is much more forgiving than failing with a cryptic
    "unknown URI scheme" error deep inside the Wyoming client.
    """
    value = (value or "").strip()
    if not value:
        return ""
    if "://" in value:
        return value
    return f"tcp://{value}"

_LOGGER = logging.getLogger("murdock.context")

# Speaker weight (plan §11): distance above the verify threshold decays
# the weight linearly, reaching 0.0 at threshold + this delta. Matches
# the plan's worked example (th=0.380, ceiling≈0.53).
_WEIGHT_CEILING_DELTA = 0.15

# Cap on HA registry terms merged into the STT bias prompt (plan §10:
# ~20–30; more terms raise the false-replacement rate on noisy input).
_HA_VOCAB_TERM_CAP = 25

# Upper bound for the ordering-critical recognition publish that runs
# before the transcript goes back. A local HA/broker answers in single
# digit milliseconds; this only caps pathological cases.
_PUBLISH_NOW_TIMEOUT = 1.0


@dataclass
class AppContext:
    settings: Settings
    db: sqlite3.Connection
    embedder: CAMPPlusEmbedder
    vad: Optional[SileroVAD]
    speakers: SpeakerStore
    unknown: UnknownStore
    ha: HomeAssistantClient
    mqtt: MQTTClient
    recognition: RecognitionLog
    info_cache: "Optional[UpstreamInfoCache]" = None
    _overrides: dict = field(default_factory=dict)
    _calibrator: Calibrator = field(default_factory=Calibrator)
    _recalibration_task: "Optional[asyncio.Task]" = None
    _recalibration_pending: bool = False
    # (fingerprint, result) of the last 2-D embedding map. Building it
    # re-embeds every stored sample, which is far too expensive to redo
    # each time somebody opens the view.
    _embedding_map_cache: "Optional[tuple]" = None
    _stt_service_store: "Optional[object]" = None
    # Running per-satellite speech-level baseline, so "quiet" means
    # quiet *for this room* rather than below some fixed number.
    _voice_style: "Optional[object]" = None
    # Microphones switched off while somebody listens to wake words.
    quiet: "Optional[QuietSatellites]" = None
    # The latest recognition per satellite, for the assistants' memory.
    heard: dict = field(default_factory=dict)
    _memory: "Optional[object]" = None
    _learner: "Optional[object]" = None
    _ai: "Optional[object]" = None
    _board: "Optional[object]" = None
    _health: "Optional[object]" = None
    _briefing: "Optional[object]" = None
    _hearing: "Optional[object]" = None

    def __post_init__(self) -> None:
        if self.quiet is None:
            self.quiet = QuietSatellites(
                self.ha,
                load=lambda: json.loads(get_setting(self.db, "quiet_satellites") or "[]"),
                save=lambda switches: set_setting(
                    self.db, "quiet_satellites", json.dumps(switches)),
            )

    # ------------------------------------------------------------------
    # Runtime-configurable settings (persisted in the settings table)
    # ------------------------------------------------------------------

    def get_verify_threshold(self, satellite_id: Optional[str] = None) -> float:
        """Return the effective verify threshold.

        If ``satellite_id`` is given and a per-satellite override is set,
        that wins over the global override, which in turn wins over the
        env/config default. Keeping the fallback chain explicit (satellite
        → global → env) avoids surprising behaviour when someone sets a
        global override and then a per-satellite one from a noisy room.
        """
        if satellite_id:
            sat_override = get_setting(self.db, f"threshold_sat_{satellite_id}")
            if sat_override:
                try:
                    return float(sat_override)
                except ValueError:
                    pass
        override = get_setting(self.db, "verify_threshold")
        if override is not None:
            try:
                return float(override)
            except ValueError:
                pass
        return self.settings.verify_threshold

    def set_verify_threshold(self, value: float) -> None:
        set_setting(self.db, "verify_threshold", str(value))
        self.speakers.threshold = value

    def get_satellite_thresholds(self) -> dict:
        """Return ``{satellite_id: threshold}`` for all explicitly set overrides."""
        cur = self.db.execute(
            "SELECT key, value FROM settings WHERE key LIKE 'threshold_sat_%' AND value != ''"
        )
        out: dict = {}
        for key, value in cur.fetchall():
            sid = key[len("threshold_sat_"):]
            if not sid or not value:
                continue
            try:
                out[sid] = float(value)
            except (TypeError, ValueError):
                continue
        return out

    def set_satellite_threshold(self, satellite_id: str, value: Optional[float]) -> None:
        """Persist (or clear) a per-satellite threshold override."""
        sid = (satellite_id or "").strip()
        if not sid:
            raise ValueError("satellite_id is required")
        if value is None:
            set_setting(self.db, f"threshold_sat_{sid}", "")
        else:
            set_setting(self.db, f"threshold_sat_{sid}", f"{float(value):.4f}")

    # ------------------------------------------------------------------
    # Margin gate + speaker weight (integration plan §11/§21)
    # ------------------------------------------------------------------

    def get_margin_gate(self, satellite_id: Optional[str] = None) -> float:
        """Minimum required distance between best and second-best speaker.

        0.0 disables the gate. Same fallback chain as the verify
        threshold: per-satellite override → global setting → off.
        """
        if satellite_id:
            sat_override = get_setting(self.db, f"margin_gate_sat_{satellite_id}")
            if sat_override:
                try:
                    return float(sat_override)
                except ValueError:
                    pass
        override = get_setting(self.db, "margin_gate")
        if override:
            try:
                return float(override)
            except ValueError:
                pass
        return 0.0

    def set_margin_gate(self, value: float) -> None:
        set_setting(self.db, "margin_gate", f"{float(value):.4f}")

    def get_satellite_margin_gates(self) -> dict:
        """Return ``{satellite_id: margin}`` for all explicit overrides."""
        cur = self.db.execute(
            "SELECT key, value FROM settings WHERE key LIKE 'margin_gate_sat_%' AND value != ''"
        )
        out: dict = {}
        for key, value in cur.fetchall():
            sid = key[len("margin_gate_sat_"):]
            if not sid or not value:
                continue
            try:
                out[sid] = float(value)
            except (TypeError, ValueError):
                continue
        return out

    def set_satellite_margin_gate(
        self, satellite_id: str, value: Optional[float]
    ) -> None:
        sid = (satellite_id or "").strip()
        if not sid:
            raise ValueError("satellite_id is required")
        if value is None:
            set_setting(self.db, f"margin_gate_sat_{sid}", "")
        else:
            set_setting(self.db, f"margin_gate_sat_{sid}", f"{float(value):.4f}")

    def compute_speaker_weight(
        self, distance: Optional[float], threshold: Optional[float]
    ) -> Optional[float]:
        """Speaker weight per plan §11: 1.0 when verified, decaying
        linearly to 0.0 at ``threshold + _WEIGHT_CEILING_DELTA``.

        A near-miss (short command, blurry embedding) keeps a partial
        weight instead of dropping to zero — speaker-bound dictionary
        entries then require a stricter lexical match rather than being
        switched off entirely.
        """
        if distance is None or threshold is None:
            return None
        ceiling = threshold + _WEIGHT_CEILING_DELTA
        if distance <= threshold:
            return 1.0
        if distance >= ceiling:
            return 0.0
        return (ceiling - distance) / (ceiling - threshold)

    def get_unknown_logging(self) -> bool:
        override = get_setting(self.db, "unknown_logging")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.unknown_logging

    def set_unknown_logging(self, enabled: bool) -> None:
        set_setting(self.db, "unknown_logging", "true" if enabled else "false")

    def get_require_match(self) -> bool:
        override = get_setting(self.db, "require_speaker_match")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.require_speaker_match

    def set_require_match(self, enabled: bool) -> None:
        set_setting(
            self.db, "require_speaker_match", "true" if enabled else "false"
        )

    def get_passthrough_when_empty(self) -> bool:
        override = get_setting(self.db, "passthrough_when_no_speakers")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.passthrough_when_no_speakers

    def set_passthrough_when_empty(self, enabled: bool) -> None:
        set_setting(
            self.db,
            "passthrough_when_no_speakers",
            "true" if enabled else "false",
        )

    # ------------------------------------------------------------------
    # Adaptive target-speaker extraction
    # ------------------------------------------------------------------

    def get_enable_extraction(self) -> bool:
        override = get_setting(self.db, "enable_extraction")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_extraction

    def set_enable_extraction(self, enabled: bool) -> None:
        set_setting(self.db, "enable_extraction", "true" if enabled else "false")

    def get_trimming_mode(self) -> str:
        """Trimming: "off", "observe" (log what it would do) or "on"."""
        from .trimming import TRIM_MODES, TRIM_OFF

        override = get_setting(self.db, "trimming")
        if override in TRIM_MODES:
            return override
        default = (self.settings.trimming or "").strip().lower()
        return default if default in TRIM_MODES else TRIM_OFF

    def set_trimming_mode(self, mode: str) -> None:
        from .trimming import TRIM_MODES

        if mode not in TRIM_MODES:
            raise ValueError(
                f"Invalid trimming mode: {mode!r} (allowed: {', '.join(TRIM_MODES)})"
            )
        set_setting(self.db, "trimming", mode)

    def get_liveness_media_boost(self) -> float:
        override = get_setting(self.db, "liveness_media_boost")
        if override:
            try:
                return max(0.0, min(0.9, float(override)))
            except ValueError:
                pass
        return float(self.settings.liveness_media_boost)

    def set_liveness_media_boost(self, value: float) -> None:
        clamped = max(0.0, min(0.9, float(value)))
        set_setting(self.db, "liveness_media_boost", f"{clamped:.4f}")

    # ------------------------------------------------------------------
    # Satellite display names
    # ------------------------------------------------------------------

    # Kept in the database rather than only in memory so the UI can name a
    # satellite that has not spoken since the last restart.

    def _stored_satellites(self, key: str) -> dict:
        try:
            data = json.loads(get_setting(self.db, key) or "{}")
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def _store_satellites(self, key: str, labels: dict) -> None:
        known = self._stored_satellites(key)
        merged = {**known, **{sat.strip(): label.strip() for sat, label in labels.items()
                              if (sat or "").strip() and (label or "").strip()}}
        if merged != known:
            set_setting(self.db, key, json.dumps(merged))

    def get_satellite_names(self) -> dict:
        """Satellite → what to call it: a name sent for it, else its room."""
        return {**self._stored_satellites("satellite_rooms"),
                **self._stored_satellites("satellite_names")}

    def remember_satellite_name(self, satellite_id: str, name: str) -> None:
        """Persist a friendly name announced over MQTT."""
        self._store_satellites("satellite_names", {satellite_id: name})

    def remember_satellite_room(self, satellite_id: str, room: str) -> None:
        """The room announced over MQTT. Home Assistant's own answer also tells
        two satellites in one room apart, so that is kept."""
        known = self._stored_satellites("satellite_rooms").get(satellite_id, "")
        if not known.startswith(f"{room} ("):
            self._store_satellites("satellite_rooms", {satellite_id: room})

    async def refresh_satellite_rooms(self) -> bool:
        """Ask Home Assistant where its satellites stand. False: no answer."""
        labels = await self.ha.satellite_labels()
        if labels is None:
            return False
        self._store_satellites("satellite_rooms", labels)
        return True

    def satellite_label(self, satellite_id: Optional[str]) -> str:
        """What a human should see for this satellite."""
        if not satellite_id:
            return ""
        return self.get_satellite_names().get(satellite_id) or satellite_id

    def classify_voice_style(
        self, satellite_id, rms, whispered: bool = False
    ) -> str:
        """Coarse label for how this utterance was spoken.

        Free: it reuses the level the whisper detector already measured.
        """
        from .voice_style import VoiceStyleTracker

        if self._voice_style is None:
            self._voice_style = VoiceStyleTracker()
        return self._voice_style.classify(
            satellite_id, rms, whispered=whispered
        )

    def get_silence_abort_sec(self) -> float:
        override = get_setting(self.db, "silence_abort_sec")
        if override is not None:
            try:
                return max(0.0, min(30.0, float(override)))
            except ValueError:
                pass
        return float(self.settings.silence_abort_sec)

    def set_silence_abort_sec(self, value: float) -> None:
        clamped = max(0.0, min(30.0, float(value)))
        set_setting(self.db, "silence_abort_sec", f"{clamped:.2f}")

    def get_silence_abort_floor(self) -> float:
        override = get_setting(self.db, "silence_abort_speech_floor")
        if override is not None:
            try:
                return max(0.0, min(2.0, float(override)))
            except ValueError:
                pass
        return float(self.settings.silence_abort_speech_floor)

    def get_cancel_words(self) -> list:
        from .cancel_word import parse_cancel_words

        override = get_setting(self.db, "cancel_words")
        raw = override if override is not None else self.settings.cancel_words
        return parse_cancel_words(raw or "")

    def set_cancel_words(self, value: str) -> None:
        set_setting(self.db, "cancel_words", (value or "").strip())

    def is_cancel_phrase(self, text: str) -> bool:
        """True when the utterance is the user calling off a false wake."""
        words = self.get_cancel_words()
        if not words:
            return False
        from .cancel_word import is_cancel

        return is_cancel(text, words)

    def get_enable_stt_prep(self) -> bool:
        override = get_setting(self.db, "enable_stt_prep")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_stt_prep

    def get_stt_patience(self) -> float:
        """Seconds to wait for a buffered main before a fallback answers.

        0 switches it off: the main then has its full timeout, and the
        fallback chain only starts once it has given up.
        """
        override = get_setting(self.db, "stt_patience_sec")
        raw = override if override is not None else getattr(
            self.settings, "stt_patience_sec", 2.5
        )
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 2.5
        return max(0.0, min(30.0, value))

    def set_stt_patience(self, value: float) -> None:
        set_setting(self.db, "stt_patience_sec", str(max(0.0, min(30.0, float(value)))))

    def get_enable_event_audio(self) -> bool:
        override = get_setting(self.db, "enable_event_audio")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return bool(getattr(self.settings, "enable_event_audio", True))

    def set_enable_event_audio(self, enabled: bool) -> None:
        set_setting(self.db, "enable_event_audio", "true" if enabled else "false")

    def get_event_audio_keep(self) -> int:
        """How many utterances keep their recordings. 0 disables storage."""
        override = get_setting(self.db, "event_audio_keep")
        raw = override if override is not None else getattr(
            self.settings, "event_audio_keep", 20
        )
        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            value = 20
        return max(0, min(200, value))

    def set_event_audio_keep(self, value: int) -> None:
        set_setting(self.db, "event_audio_keep", str(max(0, min(200, int(value)))))

    def set_enable_stt_prep(self, enabled: bool) -> None:
        set_setting(self.db, "enable_stt_prep", "true" if enabled else "false")

    def get_stt_timeout(self) -> float:
        override = get_setting(self.db, "stt_timeout_sec")
        if override:
            try:
                return max(1.0, min(120.0, float(override)))
            except ValueError:
                pass
        return float(self.settings.stt_timeout_sec)

    def get_stt_language(self) -> str:
        override = get_setting(self.db, "stt_language")
        if override is not None:
            return override.strip()
        return (self.settings.stt_language or "").strip()

    def set_stt_language(self, value: str) -> None:
        set_setting(self.db, "stt_language", (value or "").strip())

    def set_stt_timeout(self, value: float) -> None:
        clamped = max(1.0, min(120.0, float(value)))
        set_setting(self.db, "stt_timeout_sec", f"{clamped:.1f}")

    def get_extraction_threshold(self, satellite_id: Optional[str] = None) -> float:
        """Effective extraction distance ceiling.

        Mirrors the verify-threshold fallback chain: per-satellite override
        → global override → env/config default. A noisy room can therefore
        run a more lenient extraction threshold than a quiet one.
        """
        if satellite_id:
            sat = get_setting(self.db, f"extraction_threshold_sat_{satellite_id}")
            if sat:
                try:
                    return float(sat)
                except ValueError:
                    pass
        override = get_setting(self.db, "extraction_threshold")
        if override is not None:
            try:
                return float(override)
            except ValueError:
                pass
        return self.settings.extraction_threshold

    def set_extraction_threshold(self, value: float) -> None:
        set_setting(self.db, "extraction_threshold", f"{max(0.0, float(value)):.4f}")

    def get_extraction_min_region_sec(self) -> float:
        override = get_setting(self.db, "extraction_min_region_sec")
        if override is not None:
            try:
                return max(0.0, float(override))
            except ValueError:
                pass
        return max(0.0, float(self.settings.extraction_min_region_sec))

    def set_extraction_min_region_sec(self, value: float) -> None:
        set_setting(self.db, "extraction_min_region_sec", f"{max(0.0, float(value)):.3f}")

    # ------------------------------------------------------------------
    # Confidence calibration (Platt scaling)
    # ------------------------------------------------------------------

    def get_enable_calibration(self) -> bool:
        override = get_setting(self.db, "enable_calibration")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_calibration

    def set_enable_calibration(self, enabled: bool) -> None:
        set_setting(self.db, "enable_calibration", "true" if enabled else "false")

    def load_calibration(self) -> None:
        """Load persisted Platt parameters from the settings table."""
        raw = get_setting(self.db, "calibration")
        if raw:
            try:
                self._calibrator = Calibrator.from_dict(json.loads(raw))
                return
            except Exception:
                _LOGGER.warning("Stored calibration is corrupt; ignoring")
        self._calibrator = Calibrator()

    def get_calibrator(self) -> Calibrator:
        return self._calibrator

    def confidence_for(self, distance: float) -> float:
        """Return calibrated P(same speaker) if available, else 1 - distance.

        This is the single source of truth for the ``confidence`` value we
        report to HA / MQTT, so the whole pipeline reads the same number.
        """
        if self.get_enable_calibration() and self._calibrator.fitted:
            prob = self._calibrator.probability(distance)
            if prob is not None:
                return prob
        return max(0.0, 1.0 - float(distance))

    def recalibrate(self) -> Calibrator:
        """Re-fit the calibrator from the current enrollments (blocking).

        Heavy (re-embeds every stored sample), so call it off the event
        loop (``asyncio.to_thread``) or via :meth:`schedule_recalibration`.
        Persists the result to the settings table — including the
        adaptive per-speaker thresholds derived from the same pass.
        """
        from .calibration import compute_adaptive_thresholds

        distances, labels, per_speaker = self.speakers.collect_calibration_data()
        calibrator = calibrator_from_pairs(distances, labels)
        self._calibrator = calibrator
        set_setting(self.db, "calibration", json.dumps(calibrator.to_dict()))
        adaptive = compute_adaptive_thresholds(
            per_speaker, self.get_verify_threshold()
        )
        set_setting(self.db, "adaptive_thresholds", json.dumps(adaptive))
        if adaptive:
            _LOGGER.info(
                "Adaptive thresholds updated: %s",
                ", ".join(f"{n}={t}" for n, t in adaptive.items()),
            )
        return calibrator

    # ------------------------------------------------------------------
    # Adaptive per-speaker thresholds + per-satellite voice profiles
    # ------------------------------------------------------------------

    def get_enable_adaptive_thresholds(self) -> bool:
        override = get_setting(self.db, "enable_adaptive_thresholds")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_adaptive_thresholds

    def set_enable_adaptive_thresholds(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_adaptive_thresholds", "true" if enabled else "false"
        )

    def get_adaptive_thresholds(self) -> dict:
        """Return ``{speaker_name: threshold}`` (empty when none computed)."""
        raw = get_setting(self.db, "adaptive_thresholds")
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return {
                str(k): float(v) for k, v in data.items()
            } if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def get_enable_satellite_profiles(self) -> bool:
        override = get_setting(self.db, "enable_satellite_profiles")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_satellite_profiles

    def set_enable_satellite_profiles(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_satellite_profiles", "true" if enabled else "false"
        )

    def get_enable_lead_match(self) -> bool:
        override = get_setting(self.db, "enable_lead_match")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_lead_match

    def set_enable_lead_match(self, enabled: bool) -> None:
        set_setting(self.db, "enable_lead_match", "true" if enabled else "false")

    # ------------------------------------------------------------------
    # Early reject (opt-in TV/radio killer)
    # ------------------------------------------------------------------

    def get_enable_early_reject(self) -> bool:
        override = get_setting(self.db, "enable_early_reject")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_early_reject

    def set_enable_early_reject(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_early_reject", "true" if enabled else "false"
        )

    def get_early_reject_margin(self) -> float:
        override = get_setting(self.db, "early_reject_margin")
        if override is not None:
            try:
                return max(0.05, float(override))
            except ValueError:
                pass
        return max(0.05, float(self.settings.early_reject_margin))

    def set_early_reject_margin(self, value: float) -> None:
        set_setting(
            self.db, "early_reject_margin", f"{max(0.05, float(value)):.3f}"
        )

    # ------------------------------------------------------------------
    # Transcript augmentation (inject recognition context into the text)
    # ------------------------------------------------------------------

    SPEAKER_CONTEXT_MODES = ("none", "transcript")

    def get_speaker_context_mode(self) -> str:
        """How the speaker reaches the conversation agent: none | transcript."""
        override = get_setting(self.db, "speaker_context_mode")
        if override in self.SPEAKER_CONTEXT_MODES:
            return override
        # Back-compat with the pre-release boolean flag.
        legacy = get_setting(self.db, "enable_transcript_template")
        if legacy is not None and legacy.lower() in ("1", "true", "yes", "on"):
            return "transcript"
        if self.settings.speaker_context_mode in self.SPEAKER_CONTEXT_MODES:
            return self.settings.speaker_context_mode
        return "none"

    def set_speaker_context_mode(self, mode: str) -> None:
        if mode not in self.SPEAKER_CONTEXT_MODES:
            raise ValueError(
                f"Invalid speaker_context_mode: {mode!r} "
                f"(allowed: {', '.join(self.SPEAKER_CONTEXT_MODES)})"
            )
        set_setting(self.db, "speaker_context_mode", mode)

    # ------------------------------------------------------------------
    # Transcript hint delivery (plan §13)
    # ------------------------------------------------------------------

    TRANSCRIPT_HINT_MODES = ("inline", "sidecar", "clean", "auto")

    def get_transcript_hint_mode(self) -> str:
        """Where ambiguity markers go: inline | sidecar | clean | auto.

        * ``inline`` — ``[oder: …]`` stays in the transcript (default,
          the pre-0.8 behaviour).
        * ``sidecar`` — transcript stays clean, ambiguities travel in the
          recognition event; the HA integration turns them into a
          "Transkript-Hinweis" prompt line.
        * ``clean`` — markers are dropped entirely.
        * ``auto`` — sidecar when an event sink is available, else inline.
        """
        override = get_setting(self.db, "transcript_hint_mode")
        if override in self.TRANSCRIPT_HINT_MODES:
            return override
        return "inline"

    def set_transcript_hint_mode(self, mode: str) -> None:
        if mode not in self.TRANSCRIPT_HINT_MODES:
            raise ValueError(
                f"Invalid transcript_hint_mode: {mode!r} "
                f"(allowed: {', '.join(self.TRANSCRIPT_HINT_MODES)})"
            )
        set_setting(self.db, "transcript_hint_mode", mode)

    def effective_transcript_hint_mode(self) -> str:
        """Resolve ``auto`` against the sinks that are actually wired.

        Sidecar only helps when something downstream reads the event, so
        ``auto`` falls back to inline markers when neither MQTT nor the
        HA REST push is configured.
        """
        mode = self.get_transcript_hint_mode()
        if mode != "auto":
            return mode
        has_sink = False
        try:
            has_sink = bool(self.mqtt and self.mqtt.connected)
        except Exception:
            pass
        if not has_sink:
            try:
                has_sink = bool(self.ha and self.ha.configured)
            except Exception:
                pass
        return "sidecar" if has_sink else "inline"

    def get_transcript_template_known(self) -> str:
        override = get_setting(self.db, "transcript_template_known")
        if override is not None:
            return override
        return self.settings.transcript_template_known

    def set_transcript_template_known(self, value: str) -> None:
        set_setting(self.db, "transcript_template_known", value or "")

    def get_transcript_template_unknown(self) -> str:
        override = get_setting(self.db, "transcript_template_unknown")
        if override is not None:
            return override
        return self.settings.transcript_template_unknown

    def set_transcript_template_unknown(self, value: str) -> None:
        set_setting(self.db, "transcript_template_unknown", value or "")

    def schedule_recalibration(self) -> None:
        """Fire-and-forget a recalibration on the running loop, debounced.

        If a recalibration is already running, mark one as pending so a
        single follow-up pass picks up the latest enrollments instead of
        queueing one task per enrolment.
        """
        if not self.get_enable_calibration():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._recalibration_task and not self._recalibration_task.done():
            self._recalibration_pending = True
            return

        async def _run() -> None:
            try:
                while True:
                    self._recalibration_pending = False
                    try:
                        await asyncio.to_thread(self.recalibrate)
                    except Exception:
                        _LOGGER.exception("Recalibration failed")
                    if not self._recalibration_pending:
                        break
            finally:
                self._recalibration_task = None

        self._recalibration_task = loop.create_task(_run())

    def get_skip_leading_seconds(self) -> float:
        override = get_setting(self.db, "skip_leading_seconds")
        if override is not None:
            try:
                return max(0.0, float(override))
            except ValueError:
                pass
        return max(0.0, float(self.settings.skip_leading_seconds))

    def set_skip_leading_seconds(self, value: float) -> None:
        set_setting(self.db, "skip_leading_seconds", f"{max(0.0, float(value)):.3f}")

    # ------------------------------------------------------------------
    # Liveness gate (background-voice rejection)
    # ------------------------------------------------------------------

    def get_min_liveness_score(self) -> float:
        override = get_setting(self.db, "min_liveness_score")
        if override is not None:
            try:
                return max(0.0, float(override))
            except ValueError:
                pass
        return self.settings.min_liveness_score

    def set_min_liveness_score(self, value: float) -> None:
        set_setting(self.db, "min_liveness_score", f"{max(0.0, float(value)):.3f}")

    # ------------------------------------------------------------------
    # Sample-quality scoring weights (advanced tuning)
    # ------------------------------------------------------------------

    _QUALITY_WEIGHT_KEYS: tuple = (
        "speech_ratio", "snr", "liveness", "consistency", "centroid_distance",
    )

    def get_quality_weights(self) -> dict:
        """Return the effective weights dict (defaults if not overridden)."""
        from .sample_quality import DEFAULT_WEIGHTS
        result = dict(DEFAULT_WEIGHTS)
        for key in self._QUALITY_WEIGHT_KEYS:
            raw = get_setting(self.db, f"quality_weight_{key}")
            if raw is not None:
                try:
                    result[key] = max(0.0, float(raw))
                except ValueError:
                    pass
        # Normalize to sum to 1.0 so composition is stable.
        total = sum(result.values())
        if total > 1e-6:
            result = {k: v / total for k, v in result.items()}
        return result

    def get_quality_weights_source(self) -> str:
        """'override' if any weight is persisted, else 'default'."""
        for key in self._QUALITY_WEIGHT_KEYS:
            if get_setting(self.db, f"quality_weight_{key}") is not None:
                return "override"
        return "default"

    def set_quality_weights(self, weights: Optional[dict]) -> None:
        """Persist weights override (or clear when None)."""
        if weights is None:
            for key in self._QUALITY_WEIGHT_KEYS:
                set_setting(self.db, f"quality_weight_{key}", "")
            self.speakers.set_quality_weights(None)
            return
        for key in self._QUALITY_WEIGHT_KEYS:
            if key in weights:
                set_setting(
                    self.db, f"quality_weight_{key}", f"{max(0.0, float(weights[key])):.4f}"
                )
        self.speakers.set_quality_weights(self.get_quality_weights())

    # ------------------------------------------------------------------
    # Auto-enroll / aging
    # ------------------------------------------------------------------

    def get_auto_enroll(self) -> bool:
        override = get_setting(self.db, "auto_enroll")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.auto_enroll

    def set_auto_enroll(self, enabled: bool) -> None:
        set_setting(self.db, "auto_enroll", "true" if enabled else "false")

    def get_ha_url(self) -> str:
        override = get_setting(self.db, "ha_url")
        if override is not None:
            return override
        return self.settings.ha_url or ""

    def set_ha_url(self, value: str) -> None:
        set_setting(self.db, "ha_url", (value or "").strip())

    def get_ha_token(self) -> str:
        override = get_setting(self.db, "ha_token")
        if override is not None:
            return override
        return self.settings.ha_token or ""

    def has_ha_token(self) -> bool:
        return bool(self.get_ha_token())

    def set_ha_token(self, value: str) -> None:
        set_setting(self.db, "ha_token", value or "")

    def get_ha_input_text_entity(self) -> str:
        override = get_setting(self.db, "ha_input_text_entity")
        if override is not None and override:
            return override
        return self.settings.ha_input_text_entity

    def set_ha_input_text_entity(self, value: str) -> None:
        set_setting(self.db, "ha_input_text_entity", (value or "").strip())

    def get_ha_tv_entity(self) -> str:
        override = get_setting(self.db, "ha_tv_entity")
        if override is not None:
            return override
        return self.settings.ha_tv_entity or ""

    def set_ha_tv_entity(self, value: str) -> None:
        set_setting(self.db, "ha_tv_entity", (value or "").strip())

    def get_ha_confidence_entity(self) -> str:
        return get_setting(self.db, "ha_confidence_entity") or ""

    def set_ha_confidence_entity(self, value: str) -> None:
        set_setting(self.db, "ha_confidence_entity", (value or "").strip())

    def get_ha_distance_entity(self) -> str:
        return get_setting(self.db, "ha_distance_entity") or ""

    def set_ha_distance_entity(self, value: str) -> None:
        set_setting(self.db, "ha_distance_entity", (value or "").strip())

    def get_ha_nearest_entity(self) -> str:
        return get_setting(self.db, "ha_nearest_entity") or ""

    def set_ha_nearest_entity(self, value: str) -> None:
        set_setting(self.db, "ha_nearest_entity", (value or "").strip())

    def get_ha_role_entity(self) -> str:
        return get_setting(self.db, "ha_role_entity") or ""

    def set_ha_role_entity(self, value: str) -> None:
        set_setting(self.db, "ha_role_entity", (value or "").strip())

    async def apply_ha_settings(self) -> None:
        """Push current HA settings into the live client."""
        await self.ha.reconfigure(
            base_url=self.get_ha_url() or None,
            token=self.get_ha_token() or None,
            input_text_entity=self.get_ha_input_text_entity(),
            tv_entity=self.get_ha_tv_entity() or None,
            confidence_entity=self.get_ha_confidence_entity() or None,
            distance_entity=self.get_ha_distance_entity() or None,
            nearest_entity=self.get_ha_nearest_entity() or None,
            role_entity=self.get_ha_role_entity() or None,
        )
        _LOGGER.info(
            "HA client reconfigured: url=%s configured=%s",
            self.get_ha_url() or "(none)",
            self.ha.configured,
        )

    # ------------------------------------------------------------------
    # MQTT integration (auto-discovery, no token required)
    # ------------------------------------------------------------------

    def get_mqtt_enabled(self) -> bool:
        override = get_setting(self.db, "mqtt_enabled")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.mqtt_enabled

    def set_mqtt_enabled(self, enabled: bool) -> None:
        set_setting(self.db, "mqtt_enabled", "true" if enabled else "false")

    def get_mqtt_host(self) -> str:
        override = get_setting(self.db, "mqtt_host")
        if override is not None:
            return override
        return self.settings.mqtt_host or ""

    def set_mqtt_host(self, value: str) -> None:
        set_setting(self.db, "mqtt_host", (value or "").strip())

    def get_mqtt_port(self) -> int:
        raw = get_setting(self.db, "mqtt_port")
        if raw:
            try:
                return int(raw)
            except ValueError:
                pass
        return self.settings.mqtt_port

    def set_mqtt_port(self, value: int) -> None:
        set_setting(self.db, "mqtt_port", str(max(1, min(65535, value))))

    def get_mqtt_username(self) -> str:
        override = get_setting(self.db, "mqtt_username")
        if override is not None:
            return override
        return self.settings.mqtt_username or ""

    def set_mqtt_username(self, value: str) -> None:
        set_setting(self.db, "mqtt_username", (value or "").strip())

    def get_mqtt_password(self) -> str:
        override = get_setting(self.db, "mqtt_password")
        if override is not None:
            return override
        return self.settings.mqtt_password or ""

    def has_mqtt_password(self) -> bool:
        return bool(self.get_mqtt_password())

    def set_mqtt_password(self, value: str) -> None:
        set_setting(self.db, "mqtt_password", value or "")

    def get_mqtt_topic_prefix(self) -> str:
        return get_setting(self.db, "mqtt_topic_prefix") or self.settings.mqtt_topic_prefix

    def set_mqtt_topic_prefix(self, value: str) -> None:
        set_setting(self.db, "mqtt_topic_prefix", (value or "murdock").strip())

    def get_mqtt_discovery_prefix(self) -> str:
        return get_setting(self.db, "mqtt_discovery_prefix") or self.settings.mqtt_discovery_prefix

    def set_mqtt_discovery_prefix(self, value: str) -> None:
        set_setting(self.db, "mqtt_discovery_prefix", (value or "homeassistant").strip())

    async def apply_mqtt_settings(self) -> None:
        """Reconfigure and (re)start the MQTT client with current settings."""
        if self.get_mqtt_enabled():
            await self.mqtt.reconfigure(
                host=self.get_mqtt_host(),
                port=self.get_mqtt_port(),
                username=self.get_mqtt_username(),
                password=self.get_mqtt_password(),
                topic_prefix=self.get_mqtt_topic_prefix(),
                discovery_prefix=self.get_mqtt_discovery_prefix(),
            )
        else:
            await self.mqtt.stop()
        _LOGGER.info(
            "MQTT client reconfigured: host=%s enabled=%s connected=%s",
            self.get_mqtt_host() or "(none)",
            self.get_mqtt_enabled(),
            self.mqtt.connected,
        )

    # ------------------------------------------------------------------
    # Unified recognition output + context lookups (HA REST + MQTT)
    # ------------------------------------------------------------------
    #
    # The handler talks to these instead of poking ha/mqtt directly, so
    # the two transports can run side by side (or either alone). MQTT is
    # the recommended path; the REST client stays as a legacy fallback
    # for users who haven't set up a broker.

    def publish_recognition(
        self,
        *,
        speaker: str,
        confidence: float,
        satellite_id: Optional[str],
        is_known: bool,
        distance: Optional[float] = None,
        threshold: Optional[float] = None,
        nearest_speaker: Optional[str] = None,
        nearest_distance: Optional[float] = None,
        weight: Optional[float] = None,
        margin: Optional[float] = None,
        uncertain: bool = False,
        reason: Optional[str] = None,
        role: Optional[str] = None,
        ambiguities: Optional[list] = None,
        whisper: bool = False,
        whisper_score: Optional[float] = None,
        voice_style: Optional[str] = None,
        speakers: Optional[list] = None,
    ) -> None:
        """Fire-and-forget a recognition result to every configured sink.

        Pushes to MQTT (if connected) and HA REST (if configured). Both
        are scheduled as background tasks so neither blocks the Wyoming
        pipeline.
        """
        if weight is None:
            weight = self.compute_speaker_weight(distance, threshold)
        kwargs = dict(
            speaker=speaker,
            confidence=confidence,
            satellite_id=satellite_id,
            is_known=is_known,
            distance=distance,
            threshold=threshold,
            nearest_speaker=nearest_speaker,
            nearest_distance=nearest_distance,
            weight=weight,
            margin=margin,
            uncertain=uncertain,
            reason=reason,
            role=role,
            ambiguities=ambiguities,
            whisper=whisper,
            whisper_score=whisper_score,
            voice_style=voice_style,
            speakers=speakers,
        )
        kwargs["trust"] = self.note_heard(**kwargs)
        if self.mqtt.connected:
            self.mqtt.publish_async(self.mqtt.publish_recognition(**kwargs))
        if self.ha.configured:
            self.ha.publish_async(self.ha.push_recognition(**kwargs))

    async def publish_recognition_now(self, **kwargs) -> None:
        """Publish and *wait* for the sinks — ordering-critical variant.

        Home Assistant starts the intent stage within a millisecond of
        receiving the transcript, and the conversation agent's prompt is
        built there. A fire-and-forget push therefore loses the race and
        the speaker only lands in time for the *next* turn. Awaiting the
        publish before answering the satellite is what makes the speaker
        available for the current turn.

        Bounded by ``_PUBLISH_NOW_TIMEOUT`` and never raises: an
        unreachable HA or a stalled broker must not hold up a transcript.
        """
        if kwargs.get("weight") is None:
            kwargs["weight"] = self.compute_speaker_weight(
                kwargs.get("distance"), kwargs.get("threshold")
            )
        kwargs["trust"] = self.note_heard(**kwargs)
        coros = []
        if self.mqtt.connected:
            coros.append(self.mqtt.publish_recognition(**kwargs))
        if self.ha.configured:
            coros.append(self.ha.push_recognition(**kwargs))
        if not coros:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*coros, return_exceptions=True),
                timeout=_PUBLISH_NOW_TIMEOUT,
            )
        except asyncio.TimeoutError:
            _LOGGER.warning(
                "Recognition publish exceeded %.1fs — continuing",
                _PUBLISH_NOW_TIMEOUT,
            )
        except Exception:
            _LOGGER.debug("Recognition publish failed", exc_info=True)

    def note_heard(
        self, *, speaker: str, satellite_id: Optional[str], is_known: bool,
        distance: Optional[float] = None, threshold: Optional[float] = None,
        margin: Optional[float] = None, nearest_speaker: Optional[str] = None,
        nearest_distance: Optional[float] = None, reason: Optional[str] = None, **_rest,
    ) -> int:
        """Remember who was heard at a satellite, and say how sure that is."""
        from .memory import GUESS_REACH, Heard, trust_of

        name: Optional[str] = speaker
        usual = self.get_verify_threshold(satellite_id)
        if not is_known:
            # Only a voice can resemble somebody, not a television.
            name, distance = nearest_speaker, nearest_distance
            if (reason not in ("unknown", "uncertain") or distance is None
                    or distance > usual + GUESS_REACH):
                name = distance = None
        trust = trust_of(is_known=is_known, distance=distance, threshold=threshold,
                         margin=margin, usual_threshold=usual)
        if satellite_id:
            self.heard[satellite_id] = Heard(name=name, trust=trust, at=time.time())
        return trust

    def opens_or_closes_memory(
        self, satellite_id: Optional[str], *, distance: Optional[float],
        threshold: Optional[float], margin: Optional[float],
    ) -> bool:
        """Whether recognising the same person again, more or less surely
        than just before, decides differently about their personal notes."""
        from .memory import trust_of

        before = self.heard.get(satellite_id)
        if before is None or not self.memory.enabled:
            return False
        needed = self.memory.strictness
        trust = trust_of(is_known=True, distance=distance, threshold=threshold, margin=margin,
                         usual_threshold=self.get_verify_threshold(satellite_id))
        return (before.trust >= needed) != (trust >= needed)

    @property
    def memory(self):
        """What the assistants remember, created on first use."""
        if self._memory is None:
            from .memory import Memory

            self._memory = Memory(self)
        return self._memory

    @property
    def learner(self):
        if self._learner is None:
            from .memory_learning import Learner

            self._learner = Learner(self)
        return self._learner

    @property
    def ai(self):
        """The language model for Murdock's own work."""
        if self._ai is None:
            from .ai import InternalAI

            self._ai = InternalAI(self)
        return self._ai

    @property
    def board(self):
        """Messages between the assistants and whoever looks after them."""
        if self._board is None:
            from .board import Board

            self._board = Board(self)
        return self._board

    @property
    def briefing(self):
        """What the assistants know about the house before they answer."""
        if self._briefing is None:
            from .briefing import Briefing

            self._briefing = Briefing(self)
        return self._briefing

    @property
    def hearing(self):
        """Mistakes that speech-to-text keeps making."""
        if self._hearing is None:
            from .hearing import Hearing

            self._hearing = Hearing(self)
        return self._hearing

    @property
    def health(self):
        """The daily look at how well everything works."""
        if self._health is None:
            from .health import HealthCheck

            self._health = HealthCheck(self)
        return self._health

    async def is_tv_playing(self, satellite_id: Optional[str] = None) -> bool:
        """Return True if a TV is playing in the relevant room.

        Resolution order:
          1. MQTT context cache (HA pushes ``murdock/context/<room>/tv``)
          2. HA REST poll on the configured media_player entity (legacy)

        The satellite_id doubles as the room key for the per-room MQTT
        topic — satellites are named after their room in practice.
        """
        if self.mqtt.connected:
            mqtt_state = self.mqtt.is_tv_playing(room=satellite_id)
            if mqtt_state is not None:
                return mqtt_state
        # Legacy fallback: poll HA REST if a token + entity are set.
        return await self.ha.is_tv_playing()

    # ------------------------------------------------------------------
    # Media-aware gating: per-satellite × per-source restriction matrix
    # ------------------------------------------------------------------
    #
    # Stored as JSON in the settings table:
    #   {"<satellite_id>": {"<media_entity_id>": <threshold_delta>}}
    # A delta is how much that source tightens (lowers) the verify
    # threshold for that satellite while it's playing. An explicit 0
    # means "this source does not restrict this satellite" (e.g. a radio
    # in another room). Sources with no explicit entry fall back to the
    # global tv_threshold_boost when they play in the satellite's room.

    def get_media_restrictions(self) -> dict:
        raw = get_setting(self.db, "media_restrictions")
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def set_media_restriction(
        self,
        satellite_id: str,
        media_entity: str,
        delta: Optional[float],
    ) -> None:
        """Set (or clear, when delta is None) one matrix cell."""
        sat = (satellite_id or "").strip()
        ent = (media_entity or "").strip()
        if not sat or not ent:
            raise ValueError("satellite_id and media_entity are required")
        matrix = self.get_media_restrictions()
        cell = matrix.setdefault(sat, {})
        if delta is None:
            cell.pop(ent, None)
            if not cell:
                matrix.pop(sat, None)
        else:
            cell[ent] = round(max(0.0, float(delta)), 4)
        set_setting(self.db, "media_restrictions", json.dumps(matrix))

    async def compute_media_tightening(
        self,
        satellite_id: Optional[str],
        satellite_area: Optional[str],
    ) -> float:
        """How much to tighten (lower) the verify threshold right now.

        Looks at every currently-playing media player and applies, per
        source: the explicit matrix delta for this satellite if set, else
        the global boost when the source shares the satellite's room, else
        nothing. The strongest single source wins (max, not sum, so two
        playing devices don't over-restrict). Falls back to the legacy
        room-TV / REST signal when no per-source media context exists.
        """
        default_boost = float(self.settings.tv_threshold_boost)
        matrix = self.get_media_restrictions()
        sat_rules = matrix.get(satellite_id or "", {}) if satellite_id else {}
        deltas: List[float] = [0.0]

        if self.mqtt.connected:
            for media in self.mqtt.playing_media():
                ent = media.get("entity_id") or ""
                if ent in sat_rules:
                    deltas.append(max(0.0, float(sat_rules[ent])))
                elif satellite_area and media.get("area") == satellite_area:
                    deltas.append(default_boost)
                # else: different room, no explicit rule → no effect

        # Legacy fallback only when per-source media contributed nothing,
        # so the two paths never double-count.
        if max(deltas) <= 0.0:
            if await self.is_tv_playing(satellite_area or satellite_id):
                deltas.append(default_boost)

        return max(deltas)

    # ------------------------------------------------------------------
    # Speech-to-text services
    # ------------------------------------------------------------------

    @property
    def stt_services(self):
        """The service store, created on first use."""
        store = self._stt_service_store
        if store is None:
            from .stt_services import SttServiceStore

            store = SttServiceStore(self.db)
            self._stt_service_store = store
        return store

    def get_main_service(self):
        return self.stt_services.get(self.stt_services.roles().main)

    def get_fallback_services(self) -> list:
        store = self.stt_services
        return [s for s in (store.get(i) for i in store.roles().fallbacks) if s]

    def get_shadow_services(self) -> list:
        store = self.stt_services
        return [s for s in (store.get(i) for i in store.roles().shadows) if s]

    def get_fallback_on_empty(self) -> bool:
        return self.stt_services.roles().fallback_on_empty

    def unusable_answer(self, text: str, language: Optional[str]) -> Optional[str]:
        """Why a stand-in's text cannot be the answer, or None if it can.

        ``language`` is the pipeline's, or the configured one without it.
        Never raises: in doubt the text goes out.
        """
        if not self.stt_services.roles().fallback_same_language:
            return None
        from .language_guard import unusable_answer

        try:
            return unusable_answer(
                text, language or self.get_stt_language(),
                known=self.get_canonicalizer_terms,
            )
        except Exception:
            _LOGGER.exception("Language check failed — the text is used")
            return None

    def service_timeout(self, service) -> float:
        """The service's own timeout, or the global default."""
        value = (service.config or {}).get("timeout_sec") if service else None
        return float(value) if value else self.get_stt_timeout()

    def is_service_remote(self, service) -> bool:
        return service.is_remote(ha_base_url=getattr(self.ha, "base_url", None))

    def build_stt_backend(self, service):
        """A ready-to-call backend for a service, or None if incomplete.

        Every backend is labelled with the service's own name, which is
        what the recognition log shows — "Kroko" reads better than
        ``wyoming:tcp://192.168.2.25:10303``.
        """
        if service is None:
            return None
        from .stt_backend import (
            HomeAssistantSTTBackend,
            OpenAICompatibleBackend,
            VoxtralBackend,
            WyomingBackend,
        )
        from .stt_services import (
            KIND_HA,
            KIND_OPENAI,
            KIND_VOXTRAL,
            KIND_WYOMING,
        )

        cfg = service.config or {}
        language = self.get_stt_language() or None
        timeout = self.service_timeout(service)
        if service.kind == KIND_WYOMING:
            uri = cfg.get("uri") or ""
            if not uri:
                return None
            return WyomingBackend(
                uri, language=language, timeout=timeout, name=service.name,
                tail_silence=service.tail_silence_sec,
            )
        if service.kind == KIND_OPENAI:
            if not cfg.get("model"):
                return None
            return OpenAICompatibleBackend(
                api_key=cfg.get("api_key") or "",
                model=cfg["model"],
                base_url=cfg.get("base_url") or "https://api.openai.com",
                prompt=self.get_effective_vocabulary() or None,
                timeout=timeout,
                language=language,
                name=service.name,
            )
        if service.kind == KIND_VOXTRAL:
            if not cfg.get("api_key"):
                return None
            return VoxtralBackend(
                api_key=cfg["api_key"],
                model=cfg.get("model") or "voxtral-mini-latest",
                timeout=timeout,
                language=language,
                name=service.name,
            )
        if service.kind == KIND_HA:
            entity = (cfg.get("entity_id") or "").strip()
            if not entity:
                return None
            if "murdock" in entity.lower():
                _LOGGER.warning(
                    "Refusing HA STT entity %r — that is Murdock itself, and "
                    "the request would come straight back here", entity,
                )
                return None
            backend = HomeAssistantSTTBackend(
                base_url=self.ha.base_url or "",
                token=self.ha.token or "",
                entity_id=entity,
                language=language,
                timeout=timeout,
            )
            backend.name = service.name
            return backend if backend.configured else None
        return None

    def sync_upstream_from_services(self) -> None:
        """Point Describe and the language refresh at the main service.

        Only a Wyoming main has languages to report; otherwise the
        configured advertised languages speak for themselves.
        """
        if self.info_cache is None:
            return
        try:
            self.info_cache.upstream_uri = self.get_upstream_uri()
            self.info_cache.invalidate()
        except Exception:
            _LOGGER.debug("info_cache sync failed", exc_info=True)

    def get_stt_backend(self) -> str:
        """The main service's kind, in the vocabulary the handler uses.

        ``upstream`` means "stream to a Wyoming server while the user
        speaks"; anything else is a buffered request after AudioStop.
        """
        from .stt_services import KIND_WYOMING

        main = self.get_main_service()
        if main is None or main.kind == KIND_WYOMING:
            return "upstream"
        return main.kind

    # ------------------------------------------------------------------
    # Transcript quality tiers: vocabulary, dictionary
    # ------------------------------------------------------------------

    def get_enable_stt_vocabulary(self) -> bool:
        override = get_setting(self.db, "enable_stt_vocabulary")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_stt_vocabulary

    def set_enable_stt_vocabulary(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_stt_vocabulary", "true" if enabled else "false"
        )

    def get_stt_vocabulary(self) -> str:
        override = get_setting(self.db, "stt_vocabulary")
        if override is not None:
            return override
        return self.settings.stt_vocabulary

    def set_stt_vocabulary(self, value: str) -> None:
        set_setting(self.db, "stt_vocabulary", value or "")

    def get_vocabulary_store(self):
        """Lazily created store for HA registry vocabulary snapshots."""
        store = getattr(self, "_vocab_store", None)
        if store is None:
            from murdock.core.vocabulary_store import VocabularyStore

            store = VocabularyStore(self.db)
            self._vocab_store = store
        return store

    def get_vocab_selection(self) -> Optional[List[str]]:
        """Explicitly chosen mirrored terms, or None for automatic.

        None means "take the first N by priority". A stored list — even an
        empty one — means the user curated it, and only those terms go to
        the engine.
        """
        raw = get_setting(self.db, "stt_vocab_selection")
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(data, list):
            return None
        return [str(t) for t in data]

    def set_vocab_selection(self, terms: Optional[List[str]]) -> None:
        """Store a curated selection, or None to return to automatic."""
        if terms is None:
            self.db.execute(
                "DELETE FROM settings WHERE key = 'stt_vocab_selection'"
            )
            self.db.commit()
            return
        set_setting(
            self.db,
            "stt_vocab_selection",
            json.dumps([str(t) for t in terms], ensure_ascii=False),
        )

    def get_selected_ha_terms(self) -> List[str]:
        """Mirrored terms that actually go into the bias prompt."""
        try:
            available = self.get_vocabulary_store().terms()
        except Exception:
            _LOGGER.debug("Vocabulary snapshot unavailable", exc_info=True)
            return []
        selection = self.get_vocab_selection()
        if selection is None:
            return available[:_HA_VOCAB_TERM_CAP]
        # Keep snapshot order, drop entries that no longer exist, and
        # still respect the cap so a huge selection can't bloat the prompt.
        chosen = {t.casefold() for t in selection}
        return [t for t in available if t.casefold() in chosen][
            :_HA_VOCAB_TERM_CAP
        ]

    def get_effective_vocabulary(self) -> str:
        """Vocabulary prompt for the STT backends ("" when disabled).

        Manual terms first, then the selected registry terms. Capped
        because a bias prompt has a length budget (plan §10: an oversized
        list raises false replacements on noisy input) — the canonicalizer
        has no such limit and uses the full list.
        """
        if not self.get_enable_stt_vocabulary():
            return ""
        manual = self.get_stt_vocabulary().strip()
        ha_terms = self.get_selected_ha_terms()
        if not ha_terms:
            return manual
        manual_lower = manual.lower()
        extra = [t for t in ha_terms if t.lower() not in manual_lower]
        if not extra:
            return manual
        joined = ", ".join(extra)
        return f"{manual}, {joined}" if manual else joined

    def active_backend_supports_prompt(self) -> bool:
        """Whether the *active* primary backend will use the bias prompt.

        The local Wyoming upstream has no prompt field, Voxtral doesn't
        document one, and the OpenRouter request shape skips it — so on
        those the vocabulary is stored but never sent. Surfacing that
        beats showing a prompt that goes nowhere.
        """
        from .stt_services import KIND_OPENAI

        main = self.get_main_service()
        if main is None or main.kind != KIND_OPENAI:
            return False
        base = (main.config.get("base_url") or "https://api.openai.com").lower()
        return "openrouter.ai" not in base

    # ------------------------------------------------------------------
    # Whisper detection (experimental)
    # ------------------------------------------------------------------

    def get_enable_whisper_detection(self) -> bool:
        override = get_setting(self.db, "enable_whisper_detection")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return False

    def set_enable_whisper_detection(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_whisper_detection", "true" if enabled else "false"
        )

    def get_whisper_threshold(self) -> float:
        from murdock.core.whisper_detect import DEFAULT_THRESHOLD

        override = get_setting(self.db, "whisper_threshold")
        if override:
            try:
                return float(override)
            except ValueError:
                pass
        return DEFAULT_THRESHOLD

    def set_whisper_threshold(self, value: float) -> None:
        set_setting(self.db, "whisper_threshold", f"{float(value):.4f}")

    def detect_whisper(self, audio_16k: bytes):
        """Whisper features for an utterance, or None when disabled.

        Never raises: a detector hiccup must not cost the utterance.
        """
        if not audio_16k or not self.get_enable_whisper_detection():
            return None
        try:
            from murdock.core.whisper_detect import analyze_pcm

            return analyze_pcm(audio_16k, self.get_whisper_threshold())
        except Exception:
            _LOGGER.debug("Whisper detection failed", exc_info=True)
            return None

    def get_enable_canonicalizer(self) -> bool:
        override = get_setting(self.db, "enable_canonicalizer")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return False

    def set_enable_canonicalizer(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_canonicalizer", "true" if enabled else "false"
        )

    def get_canonicalizer_min_score(self) -> float:
        from murdock.core.canonicalize import DEFAULT_MIN_SCORE

        override = get_setting(self.db, "canonicalizer_min_score")
        if override:
            try:
                return float(override)
            except ValueError:
                pass
        return DEFAULT_MIN_SCORE

    def set_canonicalizer_min_score(self, value: float) -> None:
        set_setting(self.db, "canonicalizer_min_score", f"{float(value):.4f}")

    def get_canonicalizer_min_margin(self) -> float:
        from murdock.core.canonicalize import DEFAULT_MIN_MARGIN

        override = get_setting(self.db, "canonicalizer_min_margin")
        if override:
            try:
                return float(override)
            except ValueError:
                pass
        return DEFAULT_MIN_MARGIN

    def set_canonicalizer_min_margin(self, value: float) -> None:
        set_setting(self.db, "canonicalizer_min_margin", f"{float(value):.4f}")

    def get_manual_vocabulary_terms(self) -> List[str]:
        """The manually maintained terms, split into individual entries."""
        raw = self.get_stt_vocabulary()
        return [t.strip() for t in raw.split(",") if t.strip()]

    def get_canonicalizer_terms(self) -> List[str]:
        """Every valid name a transcript may be mapped onto.

        Uncapped on purpose: the 25-term limit exists because a bias
        prompt has a length budget, while a local index does not. Manual
        terms are included — they are names the user cares about by
        definition.
        """
        terms = list(self.get_manual_vocabulary_terms())
        try:
            terms.extend(self.get_vocabulary_store().terms())
        except Exception:
            _LOGGER.debug("Vocabulary snapshot unavailable", exc_info=True)
        return terms

    def canonicalize_transcript(self, transcript: str):
        """Correct near-misses of known names. Returns (text, replacements).

        Never raises: a transcript must reach the satellite even if this
        step has a bad day.
        """
        if not transcript or not self.get_enable_canonicalizer():
            return transcript, []
        try:
            from murdock.core.canonicalize import canonicalize

            terms = self.get_canonicalizer_terms()
            if not terms:
                return transcript, []
            corrected, replacements = canonicalize(
                transcript,
                terms,
                min_score=self.get_canonicalizer_min_score(),
                min_margin=self.get_canonicalizer_min_margin(),
            )
            if replacements:
                self.record_canonicalizer_hits(replacements)
            return corrected, replacements
        except Exception:
            _LOGGER.exception("Canonicalization failed — transcript unchanged")
            return transcript, []

    def record_canonicalizer_hits(self, replacements) -> None:
        """Count corrections so recurring ones can become explicit rules."""
        try:
            from murdock.core.canonicalizer_hits import CanonicalizerHits

            store = getattr(self, "_canon_hits", None)
            if store is None:
                store = CanonicalizerHits(self.db)
                self._canon_hits = store
            store.record(replacements)
        except Exception:
            _LOGGER.debug("Could not record canonicalizer hits", exc_info=True)

    def get_canonicalizer_hits(self, limit: int = 20):
        try:
            from murdock.core.canonicalizer_hits import CanonicalizerHits

            store = getattr(self, "_canon_hits", None)
            if store is None:
                store = CanonicalizerHits(self.db)
                self._canon_hits = store
            return store.top(limit=limit)
        except Exception:
            _LOGGER.debug("Could not read canonicalizer hits", exc_info=True)
            return []

    def get_enable_stt_dictionary(self) -> bool:
        override = get_setting(self.db, "enable_stt_dictionary")
        if override is not None:
            return override.lower() in ("1", "true", "yes", "on")
        return self.settings.enable_stt_dictionary

    def set_enable_stt_dictionary(self, enabled: bool) -> None:
        set_setting(
            self.db, "enable_stt_dictionary", "true" if enabled else "false"
        )

    def get_stt_dictionary(self) -> str:
        override = get_setting(self.db, "stt_dictionary")
        if override is not None:
            return override
        return self.settings.stt_dictionary

    def set_stt_dictionary(self, value: str) -> None:
        set_setting(self.db, "stt_dictionary", value or "")

    def add_correction(self, wrong: str, right: str) -> None:
        """Put a rule into the correction list, and switch the list on: a
        rule somebody agreed to and that never runs is a trap."""
        line = f"{wrong} -> {right}"
        lines = self.get_stt_dictionary().rstrip().splitlines()
        if line not in (known.strip() for known in lines):
            self.set_stt_dictionary("\n".join([*lines, line]))
        if not self.get_enable_stt_dictionary():
            self.set_enable_stt_dictionary(True)
            _LOGGER.info("Correction list switched on for a new rule")

    def get_dictionary_entries(self) -> list:
        """Parsed dictionary entries; empty when the tier is disabled."""
        if not self.get_enable_stt_dictionary():
            return []
        from .transcript_tools import parse_correction_dictionary
        return parse_correction_dictionary(self.get_stt_dictionary())

    # ------------------------------------------------------------------
    # The main service, as the handler asks for it
    # ------------------------------------------------------------------

    def get_active_cloud_backend(self):
        """The main service's backend when it is not a streaming one."""
        from .stt_services import KIND_WYOMING

        main = self.get_main_service()
        if main is None or main.kind == KIND_WYOMING:
            return None
        return self.build_stt_backend(main)

    # ------------------------------------------------------------------
    # Advertised languages (Wyoming Info)
    # ------------------------------------------------------------------
    #
    # Stored as a comma-separated string in the settings table so the
    # Wyoming info_cache can read it through a callback on every
    # Describe, meaning UI edits take effect without a service restart.

    def get_advertised_languages(self) -> Optional[List[str]]:
        raw = get_setting(self.db, "advertised_languages")
        if raw is None:
            return None
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return parts or None

    # ------------------------------------------------------------------
    # Upstream URI — derived from the Wyoming services
    # ------------------------------------------------------------------

    def get_upstream_uri(self) -> str:
        """The Wyoming server to stream to and to ask for languages.

        The main service when it is a Wyoming one; otherwise the first
        Wyoming service anywhere, so Describe still has something to ask;
        and only before any service exists, the legacy setting.
        """
        from .stt_services import KIND_WYOMING

        main = self.get_main_service()
        if main is not None and main.kind == KIND_WYOMING and main.config.get("uri"):
            return main.config["uri"]
        for service in self.stt_services.list():
            if service.kind == KIND_WYOMING and service.config.get("uri"):
                return service.config["uri"]
        override = get_setting(self.db, "upstream_uri")
        if override:
            return _normalize_wyoming_uri(override)
        return self.settings.upstream_uri

    def set_advertised_languages(self, langs: Optional[List[str]]) -> None:
        if langs:
            cleaned = [l.strip() for l in langs if l and l.strip()]
            value = ",".join(cleaned)
        else:
            value = ""
        set_setting(self.db, "advertised_languages", value)
        # Drop the upstream cache so the next Describe reflects the new
        # override (or the upstream fallback if the override was cleared).
        if self.info_cache is not None:
            try:
                self.info_cache.invalidate()
            except Exception:
                _LOGGER.exception("Failed to invalidate info_cache")


_CONTEXT: Optional[AppContext] = None


def build_context(settings: Optional[Settings] = None) -> AppContext:
    """Construct the shared application context.

    Idempotent — the first call builds and caches, subsequent calls return
    the cached instance.
    """
    global _CONTEXT
    if _CONTEXT is not None:
        return _CONTEXT

    settings = settings or get_settings()
    db = open_db(settings.db_path)
    embedder = CAMPPlusEmbedder(settings.cam_model_path)

    vad: Optional[SileroVAD] = None
    try:
        vad = SileroVAD(
            settings.vad_model_path,
            speech_threshold=settings.vad_speech_threshold,
        )
    except Exception as exc:
        _LOGGER.warning(
            "VAD not available (%s). Enrollment quality checks disabled.", exc
        )

    speakers = SpeakerStore(
        conn=db,
        embedder=embedder,
        vad=vad,
        threshold=settings.verify_threshold,
        min_enrollment_speech_ratio=settings.vad_min_speech_ratio,
    )

    unknown = UnknownStore(
        conn=db,
        ttl_hours=settings.unknown_ttl_hours,
        cleanup_interval_minutes=settings.unknown_cleanup_interval_minutes,
    )

    recognition = RecognitionLog(conn=db)

    # HA client: check DB overrides first, fall back to env.
    _ha_url = get_setting(db, "ha_url")
    _ha_token = get_setting(db, "ha_token")
    _ha_entity = get_setting(db, "ha_input_text_entity")
    _ha_tv = get_setting(db, "ha_tv_entity")
    ha = HomeAssistantClient(
        base_url=_ha_url if _ha_url is not None else settings.ha_url,
        token=_ha_token if _ha_token is not None else settings.ha_token,
        input_text_entity=(_ha_entity or None) if _ha_entity is not None else settings.ha_input_text_entity,
        tv_entity=_ha_tv if _ha_tv is not None else settings.ha_tv_entity,
        confidence_entity=get_setting(db, "ha_confidence_entity") or None,
        distance_entity=get_setting(db, "ha_distance_entity") or None,
        nearest_entity=get_setting(db, "ha_nearest_entity") or None,
        role_entity=get_setting(db, "ha_role_entity") or None,
    )

    # MQTT client: DB override first, env (addon-injected / compose) fallback.
    _mqtt_host = get_setting(db, "mqtt_host")
    _mqtt_user = get_setting(db, "mqtt_username")
    _mqtt_pass = get_setting(db, "mqtt_password")
    _mqtt_port = get_setting(db, "mqtt_port")
    mqtt = MQTTClient(
        host=_mqtt_host if _mqtt_host is not None else (settings.mqtt_host or ""),
        port=int(_mqtt_port) if _mqtt_port else settings.mqtt_port,
        username=_mqtt_user if _mqtt_user is not None else (settings.mqtt_username or ""),
        password=_mqtt_pass if _mqtt_pass is not None else (settings.mqtt_password or ""),
        topic_prefix=get_setting(db, "mqtt_topic_prefix") or settings.mqtt_topic_prefix,
        discovery_prefix=get_setting(db, "mqtt_discovery_prefix") or settings.mqtt_discovery_prefix,
    )

    _CONTEXT = AppContext(
        settings=settings,
        db=db,
        embedder=embedder,
        vad=vad,
        speakers=speakers,
        unknown=unknown,
        ha=ha,
        mqtt=mqtt,
        recognition=recognition,
    )
    # Apply the persisted threshold override, if any.
    _CONTEXT.speakers.threshold = _CONTEXT.get_verify_threshold()
    # Apply persisted quality-weight override, if any.
    if _CONTEXT.get_quality_weights_source() == "override":
        _CONTEXT.speakers.set_quality_weights(_CONTEXT.get_quality_weights())
    # Load any persisted calibration so confidence is calibrated from the
    # first recognition after a restart (no need to refit on every boot).
    _CONTEXT.load_calibration()
    # Names announced over MQTT are persisted, so a satellite keeps its
    # label across restarts and shows up named even before it next speaks.
    mqtt.on_satellite_name = _CONTEXT.remember_satellite_name
    mqtt.on_satellite_room = _CONTEXT.remember_satellite_room
    # Pre-0.11 installs configured speech-to-text as flat settings. Turn
    # them into services once, so nobody has to re-enter a key.
    try:
        from .stt_services import migrate_legacy_settings

        if migrate_legacy_settings(_CONTEXT.stt_services, db, settings):
            _CONTEXT.sync_upstream_from_services()
    except Exception:
        _LOGGER.exception("Migrating STT settings into services failed")
    return _CONTEXT


def get_context() -> AppContext:
    if _CONTEXT is None:
        return build_context()
    return _CONTEXT


def reset_context() -> None:
    global _CONTEXT
    if _CONTEXT is not None:
        try:
            _CONTEXT.db.close()
        except Exception:
            pass
    _CONTEXT = None
