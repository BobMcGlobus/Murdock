"""Satellites kept from listening while wake words are played back.

Somebody going through the recordings plays one wake word after another, and
every satellite in earshot starts to listen. So their microphones can be
switched off meanwhile, with the switch each has in Home Assistant.

Only what was switched off here is switched on again: a satellite somebody
muted stays muted. That happens when asked to, or by itself once nothing has
been played or judged for a while, because a page that is simply closed says
nothing. What is still off is remembered across a restart.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Callable, Optional

_LOGGER = logging.getLogger("murdock.quiet")

#: The satellites listen again when nothing was played or judged for this long.
IDLE_SECONDS = 15 * 60
#: How long a satellite may take to say that its microphone is off.
_SETTLE_SECONDS = 3.0
_RETRY_SECONDS = 60.0

#: A microphone's switch by its entity id: ``_mute`` on Home Assistant Voice
#: and Kiosk Satellite, ``_mute_microphones`` on the Satellite1. Not
#: ``_mute_timers``, nor what turns off a loudspeaker.
_MUTE = re.compile(r"_mute(_mic(rophone)?s?)?$")
_LOUDSPEAKER = re.compile(r"_(speakers?|media|sounds?|chimes?|timers?)_mute$")


def mute_switches(switches: dict[str, str]) -> dict[str, str]:
    """Those of a satellite's switches that turn off its microphone."""
    return {entity: state for entity, state in switches.items()
            if _MUTE.search(entity) and not _LOUDSPEAKER.search(entity)}


class QuietSatellites:
    def __init__(self, ha, load: Callable[[], list], save: Callable[[list], None],
                 idle_seconds: float = IDLE_SECONDS) -> None:
        self.ha = ha
        self._load = load
        self._save = save
        self.idle_seconds = idle_seconds
        self._lock = asyncio.Lock()
        self._until = 0.0
        self._watch: Optional[asyncio.Task] = None

    # -- what is so now -----------------------------------------------------
    async def _satellites(self) -> list[dict]:
        found = await self.ha.satellite_switches()
        if found is None:
            raise RuntimeError("Home Assistant does not answer")
        return [{**s, "mutes": mute_switches(s["switches"])} for s in found]

    def _describe(self, satellites: list[dict]) -> dict:
        there = [s for s in satellites if s["state"] not in ("unavailable", "unknown")]
        silent = [s["id"] for s in there if "on" in s["mutes"].values()]
        return {
            "on": bool(self._load()),
            "silent": silent,
            "hearing": [s["id"] for s in there if s["id"] not in silent],
            "minutes": round(self.idle_seconds / 60),
        }

    async def status(self) -> dict:
        """``on``: something was switched off here; ``silent`` and ``hearing``:
        the satellites, whoever muted them. Raises without Home Assistant."""
        return self._describe(await self._satellites())

    # -- switching ------------------------------------------------------------
    async def start(self) -> dict:
        async with self._lock:
            satellites = await self._satellites()
            off = [entity for s in satellites for entity, state in s["mutes"].items()
                   if state == "off"]
            if off:
                # Written down first: whatever happens next, they come back on.
                self._save(sorted({*self._load(), *off}))
                self.touch()
                await self.ha.call_service("switch", "turn_on", {"entity_id": off})
                satellites = await self._settled(off, "on")
            return self._describe(satellites)

    async def stop(self) -> dict:
        async with self._lock:
            ours = self._load()
            if ours:
                await self.ha.call_service("switch", "turn_off", {"entity_id": ours})
                satellites = await self._settled(ours, "off")
                states = {e: state for s in satellites for e, state in s["mutes"].items()}
                # One that is out of reach right now is tried again later.
                left = [e for e in ours if states.get(e, "off") != "off"]
                self._save(left)
                if left:
                    _LOGGER.info("Not listening again yet: %s", ", ".join(left))
                    self._until = time.monotonic() + _RETRY_SECONDS
                    self._keep_watch()
            else:
                satellites = await self._satellites()
            return self._describe(satellites)

    async def _settled(self, entities: list[str], state: str) -> list[dict]:
        """The satellites once these switches are where they should be, or
        after a moment: the switch call returns before the device has."""
        until = time.monotonic() + _SETTLE_SECONDS
        while True:
            satellites = await self._satellites()
            now = {e: at for s in satellites for e, at in s["mutes"].items()}
            if all(now.get(e, state) == state for e in entities) or time.monotonic() >= until:
                return satellites
            await asyncio.sleep(0.25)

    # -- and back by itself -----------------------------------------------------
    def touch(self) -> None:
        """Somebody is still at it. Also called at startup, for what an
        earlier run left switched off."""
        if self._load():
            self._until = time.monotonic() + self.idle_seconds
            self._keep_watch()

    def _keep_watch(self) -> None:
        if self._watch is None or self._watch.done():
            self._watch = asyncio.create_task(self._wait_and_stop())

    async def _wait_and_stop(self) -> None:
        while self._load():
            wait = self._until - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
                continue
            try:
                await self.stop()
                if not self._load():
                    _LOGGER.info("Nobody is reviewing any more: the satellites listen again")
            except Exception as exc:
                _LOGGER.warning("Could not switch the satellites on again: %s", exc)
                self._until = time.monotonic() + _RETRY_SECONDS

    def close(self) -> None:
        if self._watch is not None:
            self._watch.cancel()


__all__ = ["IDLE_SECONDS", "QuietSatellites", "mute_switches"]
