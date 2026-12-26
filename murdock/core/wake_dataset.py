"""The wake word recordings somebody has judged, kept to train on.

The proxy keeps the newest few hundred recordings and deletes the rest. One
that a person has listened to and judged is worth far more than that: a real
call from the very microphone and room, or what sets a model off by mistake.
So it is copied here, where nothing is deleted by itself:

    <wake word>/positive/<recording>.wav    was meant
    <wake word>/negative/<recording>.wav    a false alarm

Beside each lies a ``.json`` with where and when it was, and what the models
made of it.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import wave
import zipfile
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Iterable, Optional

_LOGGER = logging.getLogger("murdock.wake_dataset")

#: The folder for each label.
FOLDERS = {"wake": "positive", "false": "negative"}


def _word_folder(word: str) -> str:
    """"Okay Nabu" and "okay_nabu" are the same wake word."""
    return re.sub(r"\W+", "_", word.casefold()).strip("_") or "unknown"


def _about(row: dict) -> dict:
    """What a training run may want to know about a recording."""
    return {
        "wake_word": row["wake_word"],
        "label": row["label"],
        # Where in the recording the satellite took it for the wake word.
        "wake_word_ms": row.get("wake_word_audio_ms"),
        "satellite_id": row.get("satellite_id"),
        "recorded_at": row.get("at"),
        "judged_at": datetime.now().isoformat(timespec="seconds"),
        "verdict": row.get("verdict"),
        "checks": [{k: s.get(k) for k in ("id", "verdict", "score", "threshold")}
                   for s in row.get("stages") or []],
    }


class WakeDataset:
    def __init__(self, folder: Optional[Path]) -> None:
        self.folder = folder

    def _find(self, clip: str) -> list[Path]:
        """Everywhere a recording lies: in one place, unless a copy broke off."""
        if self.folder is None:
            return []
        return [path for label in FOLDERS.values()
                for path in self.folder.glob(f"*/{label}/*.wav") if path.name == clip]

    def update(self, row: dict, recording: Path) -> bool:
        """Keep this run's recording as its label says, or drop it when it has
        none any more. True if it is kept. Never raises."""
        clip, folder = row.get("clip"), FOLDERS.get(row.get("label") or "")
        if self.folder is None or not clip or not row.get("wake_word"):
            return False
        try:
            wanted = self.folder / _word_folder(row["wake_word"]) / folder / clip \
                if folder else None
            kept = self._find(clip)
            if wanted is not None and wanted not in kept:
                # Judged differently after its recording was deleted: the copy moves.
                source = recording if recording.exists() else next(iter(kept), None)
                if source is None:
                    return False
                wanted.parent.mkdir(parents=True, exist_ok=True)
                part = wanted.with_suffix(".part")
                shutil.copyfile(source, part)
                part.replace(wanted)
            if wanted is not None and not wanted.with_suffix(".json").exists():
                wanted.with_suffix(".json").write_text(
                    json.dumps(_about(row), ensure_ascii=False, indent=1), encoding="utf-8")
            for path in kept:
                if path != wanted:
                    path.with_suffix(".json").unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
            return wanted is not None
        except OSError as exc:
            _LOGGER.warning("Could not keep the wake word recording %s: %s", clip, exc)
            return False

    def collect(self, rows: Iterable[dict], recordings: Path) -> int:
        """Keep every judged recording that is still there and not kept yet.
        Returns how many came in."""
        if self.folder is None:
            return 0
        known = {path.name for path in self.folder.glob("*/*/*.wav")}
        return sum(self.update(row, recordings / row["clip"]) for row in rows
                   if row.get("label") and row.get("clip") and row["clip"] not in known)

    def summary(self) -> dict:
        """How many there are of each wake word, and how large it all is."""
        words: dict[str, dict] = {}
        size = 0
        for path in sorted(self.folder.glob("*/*/*.wav")) if self.folder else []:
            for label, folder in FOLDERS.items():
                if path.parent.name == folder:
                    word = words.setdefault(path.parent.parent.name, dict.fromkeys(FOLDERS, 0))
                    word[label] += 1
                    size += path.stat().st_size
        return {"words": [{"wake_word": word, **counts} for word, counts in words.items()],
                "bytes": size}

    def write_zip(self, target: BinaryIO) -> int:
        """All of it as one archive, with a ``labels.jsonl`` that lists every
        recording. Returns how many recordings are in it."""
        lines = []
        # Not compressed: speech hardly gets smaller, and it takes its time.
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
            for path in sorted(self.folder.glob("*/*/*.wav")) if self.folder else []:
                if path.parent.name not in FOLDERS.values():
                    continue
                name = path.relative_to(self.folder).as_posix()
                try:
                    about = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    with wave.open(str(path)) as sound:
                        about["seconds"] = round(sound.getnframes() / sound.getframerate(), 2)
                        about["sample_rate"] = sound.getframerate()
                except (OSError, ValueError, EOFError, wave.Error):
                    _LOGGER.warning("Left out of the export, not readable: %s", name)
                    continue
                archive.write(path, name)
                lines.append(json.dumps({"file": name, **about}, ensure_ascii=False))
            archive.writestr("labels.jsonl", "".join(line + "\n" for line in lines))
        return len(lines)


__all__ = ["FOLDERS", "WakeDataset"]
