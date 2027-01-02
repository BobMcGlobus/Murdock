"""Which Murdock entry answers for a device, and which satellite it is.

Normally there is one entry. There are two for a moment while Murdock moves
to a new address (the new entry is added before the old one is removed),
and for good with two Murdock instances. The LLM API and the public helper
are one per Home Assistant, so they pick an entry per request.

No Home Assistant imports: this is tested without it.
"""

from __future__ import annotations

from typing import Any, Collection, Iterable, Optional, Sequence


def pick_coordinator(coordinators: Iterable[Any], device_id: Optional[str]) -> Any:
    """The entry to ask about ``device_id``, or None when there is none.

    One that maps the device's satellite wins over one that does not, and
    one whose Murdock answers wins over one that is offline — during a move
    both entries map the same satellites and only the new one is reachable.
    Without any mapping for the device, the first reachable entry stands in
    (its answer is then "unknown", which is the truth).
    """
    candidates = list(coordinators)
    if not candidates:
        return None

    def rank(item: tuple[int, Any]) -> tuple[int, int, int]:
        index, coordinator = item
        maps = bool(device_id) and coordinator.satellite_for_device(device_id) is not None
        reachable = bool(getattr(coordinator, "available", False))
        return (0 if maps else 1, 0 if reachable else 1, index)

    return min(enumerate(candidates), key=rank)[1]


def pick_satellite(
    device_id: str,
    mapped: Sequence[tuple[str, Optional[str], Optional[str]]],
    *,
    own: Sequence[str] = (),
    reported: Collection[str] = (),
    area_id: Optional[str] = None,
) -> Optional[str]:
    """The satellite id Murdock knows a device under, or None.

    ``mapped`` are the satellites from the options, as (id, device, area).
    ``own`` are the device's satellite entities, ``reported`` the ids Murdock
    has sent a recognition for. It names satellites by their entity, so one
    that nobody entered in the options is found as well. ``area_id`` allows a
    device that is no satellite to go by the one in its room; a satellite
    never does, the voice at its neighbour is not the voice in front of it.
    """
    for sat_id, dev_id, _area in mapped:
        if dev_id and dev_id == device_id:
            return sat_id
    if own:
        return next((entity_id for entity_id in own if entity_id in reported), None)
    if area_id:
        for sat_id, _dev_id, area in mapped:
            if area == area_id:
                return sat_id
    return None
