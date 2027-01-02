"""Speaker enrollment, verification, and CRUD against sqlite-vec."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import struct
import time
from dataclasses import dataclass, field
from threading import RLock
from typing import Dict, List, Optional

import numpy as np

from .audio import encode_wav
from .embeddings import CAMPPlusEmbedder
from .sample_quality import QualityBreakdown, score_sample, speaker_training_quality
from .vad import SileroVAD, VADResult

_LOGGER = logging.getLogger("murdock.speaker_store")

#: Embeddings of stored samples kept in memory, under 1 KB each. Far more than
#: a household has samples; only so that replaced ones do not pile up for ever.
_MAX_CACHED_EMBEDDINGS = 2000


def _embedding_to_blob(embedding: np.ndarray) -> bytes:
    """Pack a float32 vector into the little-endian layout sqlite-vec expects."""
    flat = embedding.astype(np.float32).reshape(-1)
    return struct.pack(f"<{len(flat)}f", *flat)


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


VALID_ROLES: tuple[str, ...] = (
    "Admin",
    "Mitarbeiter",
    "Familie",
    "Bewohner",
    "Freund",
    "Fremd",
)

VALID_SAMPLE_SOURCES: tuple[str, ...] = (
    "recording",
    "upload",
    "unknown",
    "satellite",  # answers to questions a satellite asked (voice_training)
    "cli",
    "auto",  # auto-enrolled via aging/re-training
)


@dataclass
class Speaker:
    id: int
    name: str
    ha_user_id: Optional[str]
    role: Optional[str]
    enrollment_count: int
    created_at: float
    updated_at: float


@dataclass
class VerificationResult:
    is_match: bool
    matched_speaker: Optional[str]
    matched_speaker_id: Optional[int]
    distance: float
    threshold: float
    all_distances: Dict[str, float] = field(default_factory=dict)
    # True when the winning distance came from a per-satellite sub-centroid
    # rather than the speaker's global centroid.
    used_satellite_profile: bool = False
    # True when the distance alone was over ``threshold`` and the match
    # rests on the lead over everybody else (see ``LEAD_REACH``).
    by_lead: bool = False


# Minimum same-satellite samples before a sub-centroid is built. Below
# this the per-mic average is noisier than the global centroid it would
# replace.
SATELLITE_PROFILE_MIN_SAMPLES = 3

# A short command sits further from its speaker's voiceprint than a long
# sentence, while the distance to everybody else hardly changes. So a voice up
# to LEAD_REACH over the threshold still counts when it is at least LEAD_MIN
# closer than the next person. That is the threshold for everybody: an adaptive
# one may already be wider, and the two must not add up.
#
# A voiceprint of this very satellite, which often only one person has, also
# pulls strangers in that room towards its owner. That is why the general
# voiceprints alone have to agree (LEAD_MIN_GENERAL), and why it takes
# LEAD_MIN_SPEAKERS people: being closer than one other person says little.
LEAD_REACH = 0.10
LEAD_MIN = 0.15
LEAD_MIN_GENERAL = 0.10
LEAD_MIN_SPEAKERS = 3

# Speaking styles a sample can be enrolled under. "normal" is everything
# that came before styles existed, so untagged rows read as normal.
STYLE_NORMAL = "normal"
STYLE_WHISPER = "whisper"

# Whispered speech varies less than normal speech (no pitch to vary), so
# a usable centroid forms from fewer samples than a satellite profile.
WHISPER_PROFILE_MIN_SAMPLES = 2


@dataclass
class EnrollmentResult:
    speaker_id: int
    speaker_name: str
    sample_id: int
    total_samples: int
    vad: Optional[VADResult]
    warnings: List[str]
    quality: Optional[QualityBreakdown] = None


class SpeakerStore:
    """High-level API for speaker enrollment and verification.

    Wraps:
    * CAM++ embedder (CPU ONNX)
    * Silero VAD (for enrollment QC)
    * sqlite-vec backed speaker centroids

    Thread-safe for use from both the Wyoming handler and the FastAPI app.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: CAMPPlusEmbedder,
        vad: Optional[SileroVAD] = None,
        threshold: float = 0.30,
        min_enrollment_speech_ratio: float = 0.6,
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.vad = vad
        self.threshold = threshold
        self.min_enrollment_speech_ratio = min_enrollment_speech_ratio
        self._lock = RLock()
        self._quality_weights: Optional[Dict[str, float]] = None  # None = defaults
        self._sample_embeddings: Dict[bytes, np.ndarray] = {}  # by the recording's hash

    # ------------------------------------------------------------------
    # Speaker CRUD
    # ------------------------------------------------------------------

    def list_speakers(self) -> List[Speaker]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, name, ha_user_id, role, enrollment_count, "
                "created_at, updated_at FROM speakers ORDER BY name"
            ).fetchall()
        return [
            Speaker(
                id=row["id"],
                name=row["name"],
                ha_user_id=row["ha_user_id"],
                role=row["role"],
                enrollment_count=row["enrollment_count"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_speaker(self, speaker_id: int) -> Optional[Speaker]:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, name, ha_user_id, role, enrollment_count, "
                "created_at, updated_at FROM speakers WHERE id = ?",
                (speaker_id,),
            ).fetchone()
        if not row:
            return None
        return Speaker(
            id=row["id"],
            name=row["name"],
            ha_user_id=row["ha_user_id"],
            role=row["role"],
            enrollment_count=row["enrollment_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_speaker(
        self,
        name: str,
        role: Optional[str] = None,
        ha_user_id: Optional[str] = None,
    ) -> Speaker:
        """Create a speaker with no samples yet.

        Lets the user set up a speaker first and then add training audio
        later — e.g. by assigning utterances captured over the voice
        satellite. Raises ValueError on a blank or duplicate name.
        """
        name = (name or "").strip()
        if not name:
            raise ValueError("Speaker name cannot be empty")
        if role is not None and role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Allowed: {', '.join(VALID_ROLES)}"
            )
        now = time.time()
        with self._lock:
            clash = self.conn.execute(
                "SELECT id FROM speakers WHERE name = ?", (name,)
            ).fetchone()
            if clash is not None:
                raise ValueError(f"Speaker name '{name}' already exists")
            cur = self.conn.execute(
                "INSERT INTO speakers(name, ha_user_id, role, "
                "enrollment_count, created_at, updated_at) "
                "VALUES(?, ?, ?, 0, ?, ?)",
                (name, ha_user_id, role, now, now),
            )
            self.conn.commit()
            speaker_id = int(cur.lastrowid)
        created = self.get_speaker(speaker_id)
        assert created is not None
        _LOGGER.info("Created empty speaker '%s' (id=%d)", name, speaker_id)
        return created

    def get_speaker_by_name(self, name: str) -> Optional[Speaker]:
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM speakers WHERE name = ?", (name,)
            ).fetchone()
        if not row:
            return None
        return self.get_speaker(row["id"])

    def delete_speaker(self, speaker_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM speakers WHERE id = ?", (speaker_id,)
            )
            self.conn.execute(
                "DELETE FROM speaker_embeddings WHERE speaker_id = ?",
                (speaker_id,),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def list_samples(self, speaker_id: int) -> List[Dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, duration_sec, source, filename, created_at, "
                "quality_score, satellite_id, style "
                "FROM speaker_samples WHERE speaker_id = ? "
                "ORDER BY created_at DESC",
                (speaker_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_sample_audio(self, sample_id: int) -> Optional[bytes]:
        with self._lock:
            row = self.conn.execute(
                "SELECT audio FROM speaker_samples WHERE id = ?", (sample_id,)
            ).fetchone()
        return bytes(row["audio"]) if row else None

    def delete_sample(self, sample_id: int) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT speaker_id FROM speaker_samples WHERE id = ?", (sample_id,)
            ).fetchone()
        if not row:
            return False
        speaker_id = row["speaker_id"]
        self._embed_ahead(speaker_id)
        with self._lock:
            self.conn.execute("DELETE FROM speaker_samples WHERE id = ?", (sample_id,))
            self._rebuild_centroid(speaker_id)
            self.conn.commit()
            return True

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def update_speaker(
        self,
        speaker_id: int,
        name: Optional[str] = None,
        ha_user_id: Optional[str] = None,
        role: Optional[str] = None,
        clear_ha_user_id: bool = False,
        clear_role: bool = False,
    ) -> Speaker:
        """Edit a speaker's metadata. Returns the updated row.

        Pass ``clear_ha_user_id``/``clear_role`` to explicitly NULL the field.
        """
        if role is not None and role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Allowed: {', '.join(VALID_ROLES)}"
            )
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Speaker name cannot be empty")

        with self._lock:
            current = self.get_speaker(speaker_id)
            if current is None:
                raise ValueError(f"Speaker {speaker_id} not found")

            updates: List[str] = []
            params: List[object] = []
            if name is not None and name != current.name:
                clash = self.conn.execute(
                    "SELECT id FROM speakers WHERE name = ? AND id != ?",
                    (name, speaker_id),
                ).fetchone()
                if clash is not None:
                    raise ValueError(f"Speaker name '{name}' already exists")
                updates.append("name = ?")
                params.append(name)
            if clear_ha_user_id:
                updates.append("ha_user_id = NULL")
            elif ha_user_id is not None:
                updates.append("ha_user_id = ?")
                params.append(ha_user_id)
            if clear_role:
                updates.append("role = NULL")
            elif role is not None:
                updates.append("role = ?")
                params.append(role)

            if updates:
                updates.append("updated_at = ?")
                params.append(time.time())
                params.append(speaker_id)
                self.conn.execute(
                    f"UPDATE speakers SET {', '.join(updates)} WHERE id = ?",
                    params,
                )
                self.conn.commit()

        updated = self.get_speaker(speaker_id)
        assert updated is not None
        return updated

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll(
        self,
        speaker_name: str,
        pcm_bytes: bytes,
        duration_sec: float,
        ha_user_id: Optional[str] = None,
        role: Optional[str] = None,
        source: Optional[str] = None,
        filename: Optional[str] = None,
        style: str = STYLE_NORMAL,
        skip_vad: bool = False,
        satellite_id: Optional[str] = None,
    ) -> EnrollmentResult:
        """Add a new sample for ``speaker_name`` and (re)compute its centroid.

        The speaker is created on demand if it doesn't exist yet. ``role``
        is only applied when creating a brand-new speaker; existing
        speakers keep their role and must be edited via ``update_speaker``.
        """
        if role is not None and role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Allowed: {', '.join(VALID_ROLES)}"
            )
        if source is not None and source not in VALID_SAMPLE_SOURCES:
            raise ValueError(
                f"Invalid source '{source}'. Allowed: {', '.join(VALID_SAMPLE_SOURCES)}"
            )

        warnings: List[str] = []
        vad_result: Optional[VADResult] = None

        if duration_sec < 1.0:
            raise ValueError(
                f"Sample is only {duration_sec:.1f}s long; need at least "
                "1 second of audio."
            )

        if self.vad is not None and not skip_vad:
            try:
                vad_result = self.vad.analyze_pcm(pcm_bytes)
            except Exception as exc:
                _LOGGER.warning("VAD failed (%s); continuing without QC", exc)
                vad_result = None
            if vad_result is not None:
                if vad_result.peak_probability < 0.1:
                    # Model ran but produced essentially no signal — likely
                    # a model/feature mismatch. Don't block enrollment on it.
                    warnings.append(
                        "VAD returned no speech probability; skipping quality check"
                    )
                elif vad_result.speech_seconds < 1.0:
                    warnings.append(
                        f"Only {vad_result.speech_seconds:.1f}s of detected "
                        "speech — consider a longer sample"
                    )
                elif vad_result.speech_ratio < self.min_enrollment_speech_ratio:
                    warnings.append(
                        f"Low speech ratio: {vad_result.speech_ratio:.0%} "
                        f"(threshold {self.min_enrollment_speech_ratio:.0%})"
                    )

        embedding = self.embedder.embed_pcm(pcm_bytes)
        wav_bytes = encode_wav(pcm_bytes)
        now = time.time()

        # Quality scoring — get existing centroid if speaker exists
        quality: Optional[QualityBreakdown] = None
        existing_centroid: Optional[np.ndarray] = None

        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM speakers WHERE name = ?", (speaker_name,)
            ).fetchone()
            if row is None:
                cur = self.conn.execute(
                    "INSERT INTO speakers(name, ha_user_id, role, "
                    "enrollment_count, created_at, updated_at) "
                    "VALUES(?, ?, ?, 0, ?, ?)",
                    (speaker_name, ha_user_id, role, now, now),
                )
                speaker_id = int(cur.lastrowid)
            else:
                speaker_id = int(row["id"])
                # Only fill ha_user_id / role if the existing values are NULL,
                # so subsequent enrollments don't accidentally clobber edits.
                if ha_user_id is not None:
                    self.conn.execute(
                        "UPDATE speakers SET ha_user_id = COALESCE(ha_user_id, ?) "
                        "WHERE id = ?",
                        (ha_user_id, speaker_id),
                    )
                if role is not None:
                    self.conn.execute(
                        "UPDATE speakers SET role = COALESCE(role, ?) WHERE id = ?",
                        (role, speaker_id),
                    )
                # Fetch existing centroid for quality scoring
                try:
                    existing_centroid = self._get_centroid(speaker_id)
                except Exception:
                    pass

        # Compute quality score (outside lock — may be slow)
        try:
            quality = score_sample(
                pcm_bytes,
                embedder=self.embedder,
                vad=self.vad,
                centroid=existing_centroid,
                weights=self._quality_weights,
            )
        except Exception as exc:
            _LOGGER.warning("Quality scoring failed: %s", exc)

        quality_value = quality.composite if quality else None

        self._embed_ahead(speaker_id, wav_bytes)
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO speaker_samples("
                "speaker_id, audio, duration_sec, source, filename, created_at, "
                "quality_score, satellite_id, style) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (speaker_id, wav_bytes, duration_sec, source, filename, now,
                 quality_value, satellite_id, style),
            )
            sample_id = int(cur.lastrowid)

            centroid, sample_count, sat_centroids = self._compute_centroid(speaker_id)
            self._write_centroid(speaker_id, centroid)
            self._write_satellite_centroids(speaker_id, sat_centroids)
            self._write_style_centroids(speaker_id)

            self.conn.execute(
                "UPDATE speakers SET enrollment_count = ?, updated_at = ? WHERE id = ?",
                (sample_count, now, speaker_id),
            )
            self.conn.commit()

        _LOGGER.info(
            "Enrolled '%s' (id=%d, sample=%d, total=%d, quality=%.3f)",
            speaker_name, speaker_id, sample_id, sample_count,
            quality_value or 0.0,
        )
        _ = embedding  # kept for potential diagnostics
        return EnrollmentResult(
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            sample_id=sample_id,
            total_samples=sample_count,
            vad=vad_result,
            warnings=warnings,
            quality=quality,
        )

    def enroll_many(
        self,
        speaker_name: str,
        samples: List[bytes],
        *,
        satellite_id: Optional[str] = None,
        source: Optional[str] = None,
    ) -> tuple[Speaker, int]:
        """Add several samples (16 kHz mono PCM) of normal speech at once;
        the speaker, created if new, and how many samples they now have.

        :meth:`enroll` embeds everything a person has again for each sample
        and holds the store meanwhile, so ten in a row would keep commands
        waiting. Here that happens once, and either all samples are added
        or none.
        """
        speaker_name = (speaker_name or "").strip()
        if not speaker_name:
            raise ValueError("Speaker name cannot be empty")
        if source is not None and source not in VALID_SAMPLE_SOURCES:
            raise ValueError(
                f"Invalid source '{source}'. Allowed: {', '.join(VALID_SAMPLE_SOURCES)}"
            )
        if not samples:
            raise ValueError("no samples")
        rows = []
        known = self.get_speaker_by_name(speaker_name)
        with self._lock:
            centroid = self._get_centroid(known.id) if known else None
        for pcm in samples:
            duration = len(pcm) / (16000 * 2)
            if duration < 1.0:
                raise ValueError(
                    f"Sample is only {duration:.1f}s long; need at least 1 second of audio."
                )
            quality: Optional[float] = None
            try:
                quality = score_sample(
                    pcm, embedder=self.embedder, vad=self.vad, centroid=centroid,
                    weights=self._quality_weights,
                ).composite
            except Exception as exc:
                _LOGGER.warning("Quality scoring failed: %s", exc)
            rows.append((encode_wav(pcm), duration, quality))

        self._embed_ahead(known.id if known else None, *(wav for wav, _, _ in rows))
        now = time.time()
        with self._lock:
            try:
                row = self.conn.execute(
                    "SELECT id FROM speakers WHERE name = ?", (speaker_name,)
                ).fetchone()
                speaker_id = int(row["id"]) if row is not None else int(self.conn.execute(
                    "INSERT INTO speakers(name, enrollment_count, created_at, updated_at) "
                    "VALUES(?, 0, ?, ?)", (speaker_name, now, now),
                ).lastrowid)
                for wav, duration, quality in rows:
                    self.conn.execute(
                        "INSERT INTO speaker_samples("
                        "speaker_id, audio, duration_sec, source, created_at, "
                        "quality_score, satellite_id, style) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        (speaker_id, wav, duration, source, now, quality, satellite_id,
                         STYLE_NORMAL),
                    )
                centroid, total, sat_centroids = self._compute_centroid(speaker_id)
                self._write_centroid(speaker_id, centroid)
                self._write_satellite_centroids(speaker_id, sat_centroids)
                self._write_style_centroids(speaker_id)
                self.conn.execute(
                    "UPDATE speakers SET enrollment_count = ?, updated_at = ? WHERE id = ?",
                    (total, now, speaker_id),
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        _LOGGER.info("Enrolled %d samples for speaker %d (total=%d)",
                     len(rows), speaker_id, total)
        speaker = self.get_speaker(speaker_id)
        assert speaker is not None
        return speaker, total

    # ------------------------------------------------------------------
    # Aging / auto-enrollment
    # ------------------------------------------------------------------

    def auto_enroll_embedding(
        self,
        speaker_id: int,
        embedding: np.ndarray,
        audio_16k: bytes,
        duration_sec: float,
        max_auto_samples: int = 5,
        satellite_id: Optional[str] = None,
    ) -> bool:
        """Add a fresh embedding as an 'auto' sample to an existing speaker.

        ``max_auto_samples`` counts per satellite; those of an unknown one
        count together. At the cap, the new sample replaces the worst-scoring
        auto sample of the same satellite, if it scores higher. One comes, one
        goes: a satellite with more than the cap keeps its number.

        Recomputes the centroid so subsequent verifications benefit from the
        updated profile.  The sample counts as normal speech, so whispered audio
        must not get here.  Returns True if a sample was actually added.
        """
        if max_auto_samples < 1:
            return False
        now = time.time()
        wav_bytes = encode_wav(audio_16k)

        # Score the new sample (outside lock — may be slow)
        new_quality: Optional[float] = None
        try:
            centroid_for_score: Optional[np.ndarray] = None
            with self._lock:
                centroid_for_score = self._get_centroid(speaker_id)
            q = score_sample(
                audio_16k,
                embedder=self.embedder,
                vad=self.vad,
                centroid=centroid_for_score,
                weights=self._quality_weights,
            )
            new_quality = q.composite
        except Exception as exc:
            _LOGGER.warning("Quality scoring failed for auto-enroll: %s", exc)

        self._embed_ahead(speaker_id, wav_bytes)
        with self._lock:
            auto_samples = self.conn.execute(
                "SELECT id, quality_score FROM speaker_samples "
                "WHERE speaker_id = ? AND source = 'auto' AND satellite_id IS ? "
                "ORDER BY created_at ASC",
                (speaker_id, satellite_id),
            ).fetchall()

            if len(auto_samples) >= max_auto_samples:
                # Smart replacement: find the worst-scoring auto sample
                if new_quality is not None:
                    worst_id = None
                    worst_score = new_quality  # Only replace if we're better
                    for row in auto_samples:
                        s = row["quality_score"]
                        if s is None or s < worst_score:
                            worst_score = s if s is not None else -1.0
                            worst_id = row["id"]
                    if worst_id is None:
                        _LOGGER.debug(
                            "Auto-enroll skipped for speaker_id=%d: "
                            "new sample (%.3f) not better than worst existing",
                            speaker_id, new_quality,
                        )
                        return False
                else:
                    # No quality score — the oldest goes
                    worst_id = auto_samples[0]["id"]
                self.conn.execute(
                    "DELETE FROM speaker_samples WHERE id = ?", (worst_id,),
                )

            self.conn.execute(
                "INSERT INTO speaker_samples("
                "speaker_id, audio, duration_sec, source, filename, created_at, "
                "quality_score, satellite_id) "
                "VALUES(?, ?, ?, 'auto', NULL, ?, ?, ?)",
                (speaker_id, wav_bytes, duration_sec, now, new_quality, satellite_id),
            )

            centroid, sample_count, sat_centroids = self._compute_centroid(speaker_id)
            self._write_centroid(speaker_id, centroid)
            self._write_satellite_centroids(speaker_id, sat_centroids)
            self._write_style_centroids(speaker_id)
            self.conn.execute(
                "UPDATE speakers SET enrollment_count = ?, updated_at = ? WHERE id = ?",
                (sample_count, now, speaker_id),
            )
            self.conn.commit()

        _LOGGER.info(
            "Auto-enrolled fresh embedding for speaker_id=%d "
            "(%.2fs, quality=%.3f, total=%d, cap per satellite=%d)",
            speaker_id, duration_sec, new_quality or 0.0,
            sample_count, max_auto_samples,
        )
        return True

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_pcm(
        self,
        pcm_bytes: bytes,
        threshold: Optional[float] = None,
    ) -> VerificationResult:
        """Verify PCM audio against all enrolled speakers."""
        try:
            embedding = self.embedder.embed_pcm(pcm_bytes)
        except ValueError as exc:
            _LOGGER.debug("Embedding failed: %s", exc)
            return VerificationResult(
                is_match=False,
                matched_speaker=None,
                matched_speaker_id=None,
                distance=2.0,
                threshold=threshold or self.threshold,
            )
        return self.verify_embedding(embedding, threshold=threshold)

    def verify_embedding(
        self,
        embedding: np.ndarray,
        threshold: Optional[float] = None,
        *,
        satellite_id: Optional[str] = None,
        speaker_thresholds: Optional[Dict[str, float]] = None,
        global_threshold: Optional[float] = None,
        tighten: float = 0.0,
        whisper: bool = False,
        accept_lead: bool = False,
    ) -> VerificationResult:
        """Score an embedding against the enrolled speakers.

        ``threshold`` is the base acceptance distance (already resolved
        for the satellite, i.e. a per-satellite override when one exists).

        Optional refinements, all default-off so old callers behave as
        before:

        * ``satellite_id`` — also score against per-satellite
          sub-centroids; a speaker's effective distance is the minimum of
          global and same-mic distance (a different microphone can only
          stop hurting, never start helping impostors much).
        * ``speaker_thresholds`` — adaptive per-speaker thresholds (from
          calibration). The winner is gated by its own threshold; the
          satellite override is preserved as a delta on top
          (``threshold - global_threshold``), so a "noisy kitchen +0.05"
          keeps applying to adaptive speakers too.
        * ``tighten`` — context tightening (media playing in the room),
          subtracted from whichever threshold won.
        * ``whisper`` — the utterance was whispered, so also score against
          each speaker's whisper centroid (if they enrolled whispered
          samples). Whispering strips the pitch and moves the embedding a
          long way; the same-style centroid is the only thing that closes
          that gap. The threshold is *not* relaxed — without a whisper
          profile the result stays "unknown", which is what stops this
          from becoming a way past the gate.
        * ``accept_lead`` — also accept a voice a little over its threshold
          when it is clearly closer than anybody else's (``LEAD_REACH``).
          ``threshold`` in the result stays the strict one, ``by_lead``
          says that the match needed this.
        """
        base = threshold if threshold is not None else self.threshold
        glob = global_threshold if global_threshold is not None else base
        sat_delta = base - glob
        blob = _embedding_to_blob(embedding)

        with self._lock:
            rows = self.conn.execute(
                "SELECT se.speaker_id AS speaker_id, s.name AS name, "
                "       vec_distance_cosine(se.embedding, ?) AS distance "
                "FROM speaker_embeddings se "
                "JOIN speakers s ON s.id = se.speaker_id "
                "ORDER BY distance LIMIT 10",
                (blob,),
            ).fetchall()
            style_map: Dict[int, np.ndarray] = {}
            if whisper:
                style_rows = self.conn.execute(
                    "SELECT speaker_id, embedding "
                    "FROM speaker_style_centroids WHERE style = ?",
                    (STYLE_WHISPER,),
                ).fetchall()
                style_map = {
                    int(r["speaker_id"]): _blob_to_embedding(bytes(r["embedding"]))
                    for r in style_rows
                }

            sub_map: Dict[int, np.ndarray] = {}
            if satellite_id:
                sub_rows = self.conn.execute(
                    "SELECT speaker_id, embedding "
                    "FROM speaker_satellite_centroids WHERE satellite_id = ?",
                    (satellite_id,),
                ).fetchall()
                sub_map = {
                    int(r["speaker_id"]): _blob_to_embedding(bytes(r["embedding"]))
                    for r in sub_rows
                }

        if not rows:
            return VerificationResult(
                is_match=False,
                matched_speaker=None,
                matched_speaker_id=None,
                distance=2.0,
                threshold=max(0.0, base - tighten),
            )

        # Effective distance per candidate: the best of the global
        # centroid, the same-mic sub-centroid and — for a whispered
        # utterance — the same-style centroid. Each extra voiceprint can
        # only ever lower the distance for the speaker it belongs to, so
        # this never helps an impostor who has no such profile.
        candidates: List[tuple[float, sqlite3.Row, bool]] = []
        for row in rows:
            dist = float(row["distance"])
            used_sub = False
            sub = sub_map.get(int(row["speaker_id"]))
            if sub is not None:
                sub_dist = CAMPPlusEmbedder.cosine_distance(embedding, sub)
                if sub_dist < dist:
                    dist, used_sub = sub_dist, True
            style_centroid = style_map.get(int(row["speaker_id"]))
            if style_centroid is not None:
                style_dist = CAMPPlusEmbedder.cosine_distance(
                    embedding, style_centroid
                )
                if style_dist < dist:
                    dist, used_sub = style_dist, True
            candidates.append((dist, row, used_sub))
        candidates.sort(key=lambda c: c[0])

        all_distances = {c[1]["name"]: float(c[0]) for c in candidates}
        best_dist, best_row, best_sub = candidates[0]
        best_name = best_row["name"]

        if speaker_thresholds and best_name in speaker_thresholds:
            effective_threshold = float(speaker_thresholds[best_name]) + sat_delta
        else:
            effective_threshold = base
        effective_threshold = max(0.0, effective_threshold - tighten)

        is_match = best_dist <= effective_threshold
        by_lead = False
        if accept_lead and not is_match and len(candidates) >= LEAD_MIN_SPEAKERS:
            general = {int(r["speaker_id"]): float(r["distance"]) for r in rows}
            own = general.pop(int(best_row["speaker_id"]))
            by_lead = (
                best_dist <= max(0.0, base - tighten) + LEAD_REACH
                and candidates[1][0] - best_dist >= LEAD_MIN
                and min(general.values()) - own >= LEAD_MIN_GENERAL
            )
            is_match = by_lead

        return VerificationResult(
            is_match=is_match,
            matched_speaker=best_name if is_match else None,
            matched_speaker_id=int(best_row["speaker_id"]) if is_match else None,
            distance=best_dist,
            threshold=effective_threshold,
            all_distances=all_distances,
            used_satellite_profile=bool(best_sub),
            by_lead=by_lead,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_centroid(self, speaker_id: int) -> Optional[np.ndarray]:
        """Read the current centroid from speaker_embeddings, or None."""
        row = self.conn.execute(
            "SELECT embedding FROM speaker_embeddings WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()
        if row is None:
            return None
        return _blob_to_embedding(bytes(row["embedding"]))

    def set_quality_weights(self, weights: Optional[Dict[str, float]]) -> None:
        """Set custom quality scoring weights (None = defaults)."""
        self._quality_weights = weights

    def get_speaker_training_quality(self, speaker_id: int) -> float:
        """Compute aggregate training quality for a speaker."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT quality_score FROM speaker_samples "
                "WHERE speaker_id = ? AND quality_score IS NOT NULL",
                (speaker_id,),
            ).fetchall()
        scores = [float(r["quality_score"]) for r in rows]
        return speaker_training_quality(scores)

    def speaker_health(self, speaker_id: int) -> dict:
        """Profile health: per-sample drift from the centroid + aging stats.

        Re-embeds every stored sample (blocking — call off the event
        loop) and reports, per sample, its cosine distance to the
        *current* centroid plus age and quality. Samples that drifted far
        from the centroid are flagged so the user can prune bad takes;
        the quality trend (newest vs. oldest half) shows whether
        auto-enroll is improving or degrading the profile over time.
        """
        from .audio import decode_wav, to_mono_16k_pcm

        samples = self.list_samples(speaker_id)  # newest first
        entries: List[tuple[Dict, np.ndarray]] = []
        for s in samples:
            wav = self.get_sample_audio(s["id"])
            if wav is None:
                continue
            try:
                pcm, rate, width, channels = decode_wav(wav)
                pcm = to_mono_16k_pcm(pcm, rate, width, channels)
                emb = self.embedder.embed_pcm(pcm)
            except Exception as exc:
                _LOGGER.debug("Health: skipping sample %d: %s", s["id"], exc)
                continue
            entries.append((s, emb))

        if not entries:
            return {
                "speaker_id": speaker_id,
                "sample_count": len(samples),
                "embedded_count": 0,
                "samples": [],
                "spread_avg": None,
                "spread_max": None,
                "quality_trend": None,
            }

        centroid = CAMPPlusEmbedder.average([e for _s, e in entries])
        now = time.time()
        out: List[Dict] = []
        dists: List[float] = []
        for s, emb in entries:
            d = float(CAMPPlusEmbedder.cosine_distance(emb, centroid))
            dists.append(d)
            out.append({
                "id": s["id"],
                "source": s.get("source"),
                "created_at": s["created_at"],
                "age_days": round((now - s["created_at"]) / 86400.0, 2),
                "quality_score": s.get("quality_score"),
                "centroid_distance": round(d, 4),
            })

        # Quality trend: newest half vs. oldest half of the scored samples
        # (list is newest-first). Positive = profile improving over time.
        scored = [x["quality_score"] for x in out if x["quality_score"] is not None]
        quality_trend: Optional[float] = None
        if len(scored) >= 4:
            half = len(scored) // 2
            newest = sum(scored[:half]) / half
            oldest = sum(scored[-half:]) / half
            quality_trend = round(newest - oldest, 4)

        return {
            "speaker_id": speaker_id,
            "sample_count": len(samples),
            "embedded_count": len(out),
            "samples": out,
            "spread_avg": round(sum(dists) / len(dists), 4),
            "spread_max": round(max(dists), 4),
            "quality_trend": quality_trend,
        }

    def rescore_all_samples(self, speaker_id: int) -> int:
        """Recompute quality scores for all samples of a speaker.

        Returns the number of samples rescored.
        """
        with self._lock:
            centroid = self._get_centroid(speaker_id)
            rows = self.conn.execute(
                "SELECT id, audio FROM speaker_samples WHERE speaker_id = ? ORDER BY id",
                (speaker_id,),
            ).fetchall()

        count = 0
        for row in rows:
            try:
                from .audio import decode_wav, to_mono_16k_pcm
                pcm, rate, width, channels = decode_wav(bytes(row["audio"]))
                pcm = to_mono_16k_pcm(pcm, rate, width, channels)
                q = score_sample(
                    pcm,
                    embedder=self.embedder,
                    vad=self.vad,
                    centroid=centroid,
                    weights=self._quality_weights,
                )
                with self._lock:
                    self.conn.execute(
                        "UPDATE speaker_samples SET quality_score = ? WHERE id = ?",
                        (q.composite, row["id"]),
                    )
                count += 1
            except Exception as exc:
                _LOGGER.warning("Failed to rescore sample %d: %s", row["id"], exc)

        with self._lock:
            self.conn.commit()
        return count

    def collect_calibration_data(
        self,
    ) -> tuple[List[float], List[int], Dict[str, Dict[str, List[float]]]]:
        """Build calibration pairs plus per-speaker score distributions.

        Returns ``(distances, labels, per_speaker)``:

        * genuine (label 1): each sample vs. its speaker's leave-one-out
          centroid — honest, since the sample isn't in its own reference.
        * impostor (label 0): each sample vs. every other speaker's full
          centroid.
        * per_speaker: ``{name: {"genuine": [...], "impostor": [...]}}``
          where a speaker's impostor scores are *other people's* samples
          measured against *this speaker's* centroid — exactly the
          distribution that decides this speaker's false-accept risk.
          Feeds the adaptive per-speaker thresholds.

        Mirrors the verify path (sample-embedding vs. centroid). Audio is
        decoded under the lock, embedded outside it (the embedder
        serialises internally), so a recalibration doesn't block the
        verify path for long.
        """
        from .audio import decode_wav, to_mono_16k_pcm

        # 1. Pull every sample's audio under the lock, grouped by speaker.
        with self._lock:
            speaker_rows = self.conn.execute(
                "SELECT id, name FROM speakers ORDER BY id"
            ).fetchall()
            names: Dict[int, str] = {
                int(r["id"]): r["name"] for r in speaker_rows
            }
            audio_by_speaker: Dict[int, List[bytes]] = {}
            for srow in speaker_rows:
                sid = int(srow["id"])
                rows = self.conn.execute(
                    "SELECT audio FROM speaker_samples WHERE speaker_id = ? ORDER BY id",
                    (sid,),
                ).fetchall()
                audio_by_speaker[sid] = [bytes(r["audio"]) for r in rows]

        # 2. Embed every sample (outside the lock).
        emb_by_speaker: Dict[int, List[np.ndarray]] = {}
        for sid, blobs in audio_by_speaker.items():
            embs: List[np.ndarray] = []
            for blob in blobs:
                try:
                    pcm, rate, width, channels = decode_wav(blob)
                    pcm = to_mono_16k_pcm(pcm, rate, width, channels)
                    embs.append(self.embedder.embed_pcm(pcm))
                except Exception as exc:
                    _LOGGER.debug("Calibration: skipping a sample: %s", exc)
            if embs:
                emb_by_speaker[sid] = embs

        # 3. Full centroids per speaker (for impostor scoring).
        centroids: Dict[int, np.ndarray] = {}
        for sid, embs in emb_by_speaker.items():
            try:
                centroids[sid] = CAMPPlusEmbedder.average(embs)
            except ValueError:
                continue

        distances: List[float] = []
        labels: List[int] = []
        per_speaker: Dict[str, Dict[str, List[float]]] = {}

        def _stats(sid: int) -> Dict[str, List[float]]:
            name = names.get(sid, str(sid))
            return per_speaker.setdefault(name, {"genuine": [], "impostor": []})

        sids = list(emb_by_speaker.keys())
        for sid, embs in emb_by_speaker.items():
            n = len(embs)
            for i, e in enumerate(embs):
                # genuine — leave-one-out centroid
                if n >= 2:
                    others = [embs[j] for j in range(n) if j != i]
                    try:
                        loo = CAMPPlusEmbedder.average(others)
                        d = CAMPPlusEmbedder.cosine_distance(e, loo)
                        distances.append(d)
                        labels.append(1)
                        _stats(sid)["genuine"].append(d)
                    except ValueError:
                        pass
                # impostor — vs. other speakers' centroids. The score
                # belongs to the *target* speaker's distribution (osid):
                # it measures how close strangers get to their profile.
                for osid in sids:
                    if osid == sid or osid not in centroids:
                        continue
                    d = CAMPPlusEmbedder.cosine_distance(e, centroids[osid])
                    distances.append(d)
                    labels.append(0)
                    _stats(osid)["impostor"].append(d)

        return distances, labels, per_speaker

    def _sample_embedding(self, wav: bytes) -> np.ndarray:
        """The embedding of a stored sample, computed once per recording.

        Every learned command rebuilds the centroids from all samples.
        """
        from .audio import decode_wav, to_mono_16k_pcm
        key = hashlib.blake2b(wav, digest_size=16).digest()
        emb = self._sample_embeddings.get(key)
        if emb is None:
            pcm, rate, width, channels = decode_wav(wav)
            emb = self.embedder.embed_pcm(to_mono_16k_pcm(pcm, rate, width, channels))
            if len(self._sample_embeddings) >= _MAX_CACHED_EMBEDDINGS:
                self._sample_embeddings.clear()
            self._sample_embeddings[key] = emb
        return emb

    def _embed_ahead(self, speaker_id: Optional[int], *new: bytes) -> None:
        """Embed a speaker's samples, and ``new`` ones, without the lock.

        After a restart none is known yet, which takes seconds. Verification
        and the assistants' memory need the lock, and somebody is waiting for
        an answer. Call this before taking it to rebuild the centroids.
        """
        with self._lock:
            stored = [bytes(row["audio"]) for row in self.conn.execute(
                "SELECT audio FROM speaker_samples WHERE speaker_id = ?", (speaker_id,))]
        for wav in (*stored, *new):
            try:
                self._sample_embedding(wav)
            except ValueError:
                pass  # the rebuild skips it too, and says so

    def _compute_centroid(
        self, speaker_id: int
    ) -> tuple[np.ndarray, int, Dict[str, np.ndarray]]:
        """Re-embed all samples → (global centroid, count, per-satellite centroids).

        Per-satellite centroids are built from samples tagged with a
        satellite_id, one pass for everything so an enroll never embeds a
        sample twice. Satellites with fewer than
        ``SATELLITE_PROFILE_MIN_SAMPLES`` tagged samples get no
        sub-centroid (too noisy to beat the global one).
        """
        rows = self.conn.execute(
            "SELECT audio, satellite_id, style FROM speaker_samples "
            "WHERE speaker_id = ? ORDER BY id",
            (speaker_id,),
        ).fetchall()
        embeddings: List[np.ndarray] = []
        whisper_embeddings: List[np.ndarray] = []
        per_sat: Dict[str, List[np.ndarray]] = {}
        for row in rows:
            try:
                emb = self._sample_embedding(bytes(row["audio"]))
            except ValueError as exc:
                _LOGGER.warning("Skipping sample during centroid rebuild: %s", exc)
                continue
            style = (row["style"] if "style" in row.keys() else None) or STYLE_NORMAL
            if style == STYLE_WHISPER:
                # Deliberately excluded from the global and per-satellite
                # centroids: a whispered sample would drag the normal
                # voiceprint toward a voice that has no pitch, making
                # ordinary recognition worse for everyone.
                whisper_embeddings.append(emb)
                continue
            embeddings.append(emb)
            sat = row["satellite_id"]
            if sat:
                per_sat.setdefault(sat, []).append(emb)

        style_centroids: Dict[str, tuple] = {}
        if len(whisper_embeddings) >= WHISPER_PROFILE_MIN_SAMPLES:
            style_centroids[STYLE_WHISPER] = (
                CAMPPlusEmbedder.average(whisper_embeddings),
                len(whisper_embeddings),
            )
        self._pending_style_centroids = style_centroids

        if not embeddings:
            return np.zeros(CAMPPlusEmbedder.EMBEDDING_DIM, dtype=np.float32), 0, {}
        centroid = CAMPPlusEmbedder.average(embeddings)
        sat_centroids = {
            sat: (CAMPPlusEmbedder.average(embs), len(embs))
            for sat, embs in per_sat.items()
            if len(embs) >= SATELLITE_PROFILE_MIN_SAMPLES
        }
        return centroid, len(embeddings), sat_centroids

    def _write_style_centroids(self, speaker_id: int) -> None:
        """Replace the speaker's per-style centroids (whisper for now).

        Reads what the last rebuild computed, so callers only have to do
        what they already did for satellites.
        """
        style_centroids = getattr(self, "_pending_style_centroids", {}) or {}
        self.conn.execute(
            "DELETE FROM speaker_style_centroids WHERE speaker_id = ?",
            (speaker_id,),
        )
        now = time.time()
        for style, (centroid, count) in style_centroids.items():
            self.conn.execute(
                "INSERT INTO speaker_style_centroids("
                "speaker_id, style, embedding, sample_count, updated_at) "
                "VALUES(?, ?, ?, ?, ?)",
                (speaker_id, style, _embedding_to_blob(centroid), count, now),
            )
        self._pending_style_centroids = {}

    def whisper_profile_counts(self) -> Dict[int, int]:
        """``{speaker_id: whispered sample count}`` for the UI."""
        rows = self.conn.execute(
            "SELECT speaker_id, COUNT(*) AS n FROM speaker_samples "
            "WHERE style = ? GROUP BY speaker_id",
            (STYLE_WHISPER,),
        ).fetchall()
        return {int(r["speaker_id"]): int(r["n"]) for r in rows}

    def _write_satellite_centroids(
        self, speaker_id: int,
        sat_centroids: Dict[str, tuple[np.ndarray, int]],
    ) -> None:
        """Replace the speaker's per-satellite sub-centroids."""
        self.conn.execute(
            "DELETE FROM speaker_satellite_centroids WHERE speaker_id = ?",
            (speaker_id,),
        )
        now = time.time()
        for sat, (centroid, count) in sat_centroids.items():
            self.conn.execute(
                "INSERT INTO speaker_satellite_centroids("
                "speaker_id, satellite_id, embedding, sample_count, updated_at) "
                "VALUES(?, ?, ?, ?, ?)",
                (speaker_id, sat, _embedding_to_blob(centroid), count, now),
            )

    def voiceprints(self, satellite_id: Optional[str] = None) -> List[Dict]:
        """Every enrolled speaker's centroid and, when ``satellite_id`` has
        one, the same-microphone sub-centroid: ``{"id", "name", "centroid",
        "satellite"}`` (``satellite`` None without one)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT se.speaker_id AS speaker_id, s.name AS name, se.embedding AS embedding "
                "FROM speaker_embeddings se JOIN speakers s ON s.id = se.speaker_id",
            ).fetchall()
            subs = {}
            if satellite_id:
                subs = {
                    int(r["speaker_id"]): _blob_to_embedding(bytes(r["embedding"]))
                    for r in self.conn.execute(
                        "SELECT speaker_id, embedding FROM speaker_satellite_centroids "
                        "WHERE satellite_id = ?", (satellite_id,),
                    ).fetchall()
                }
        return [
            {"id": int(r["speaker_id"]), "name": r["name"],
             "centroid": _blob_to_embedding(bytes(r["embedding"])),
             "satellite": subs.get(int(r["speaker_id"]))}
            for r in rows
        ]

    def list_satellite_profiles(self, speaker_id: int) -> Dict[str, int]:
        """Return ``{satellite_id: sample_count}`` for the speaker's sub-profiles."""
        rows = self.conn.execute(
            "SELECT satellite_id, sample_count FROM speaker_satellite_centroids "
            "WHERE speaker_id = ?", (speaker_id,),
        ).fetchall()
        return {row["satellite_id"]: int(row["sample_count"]) for row in rows}

    def _write_centroid(self, speaker_id: int, centroid: np.ndarray) -> None:
        # sqlite-vec's vec0 virtual tables don't support ON CONFLICT / UPSERT,
        # so we always DELETE the existing row before INSERTing the new one.
        self.conn.execute(
            "DELETE FROM speaker_embeddings WHERE speaker_id = ?",
            (speaker_id,),
        )
        if centroid.size == 0 or float(np.linalg.norm(centroid)) < 1e-9:
            return
        blob = _embedding_to_blob(centroid)
        self.conn.execute(
            "INSERT INTO speaker_embeddings(speaker_id, embedding) VALUES(?, ?)",
            (speaker_id, blob),
        )

    def _rebuild_centroid(self, speaker_id: int) -> None:
        centroid, sample_count, sat_centroids = self._compute_centroid(speaker_id)
        self._write_centroid(speaker_id, centroid)
        self._write_satellite_centroids(speaker_id, sat_centroids)
        self._write_style_centroids(speaker_id)
        self.conn.execute(
            "UPDATE speakers SET enrollment_count = ?, updated_at = ? WHERE id = ?",
            (sample_count, time.time(), speaker_id),
        )
