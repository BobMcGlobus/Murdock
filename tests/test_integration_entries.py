"""More than one Murdock entry at a time.

Moving Murdock to a new address means adding the new entry before the old
one is removed. The second entry's setup used to fail with "API murdock
is already registered" — every entry registered the LLM API under the
integration's id — and the failed setup left its event, MQTT and poll
subscriptions running, so each retry added another set.

Parsed or loaded by path rather than imported: the integration needs Home
Assistant to import, which the test image deliberately does not carry.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
from types import SimpleNamespace

_COMPONENT = (
    pathlib.Path(__file__).resolve().parent.parent
    / "custom_components" / "murdock"
)


def _selection():
    spec = importlib.util.spec_from_file_location(
        "murdock_selection", _COMPONENT / "selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _coordinator(name, *, maps=(), available=True):
    return SimpleNamespace(
        name=name, available=available,
        satellite_for_device=lambda device: "sat" if device in maps else None,
    )


# --- which entry answers ---------------------------------------------------------


def test_the_entry_mapping_the_device_answers_for_it():
    pick = _selection().pick_coordinator
    wohnzimmer = _coordinator("a", maps={"dev-wohnzimmer"})
    bad = _coordinator("b", maps={"dev-bad"})
    assert pick([wohnzimmer, bad], "dev-bad") is bad
    assert pick([wohnzimmer, bad], "dev-wohnzimmer") is wohnzimmer


def test_during_a_move_the_reachable_entry_wins():
    """Both entries map the same satellites; only the new address answers."""
    pick = _selection().pick_coordinator
    old = _coordinator("old", maps={"dev"}, available=False)
    new = _coordinator("new", maps={"dev"}, available=True)
    assert pick([old, new], "dev") is new


def test_without_a_mapping_the_first_reachable_entry_stands_in():
    pick = _selection().pick_coordinator
    offline = _coordinator("offline", available=False)
    online = _coordinator("online")
    assert pick([offline, online], "unmapped") is online
    assert pick([offline, online], None) is online
    assert pick([offline], "unmapped") is offline


def test_no_entry_no_coordinator():
    assert _selection().pick_coordinator([], "dev") is None


def test_the_selection_needs_no_home_assistant():
    tree = ast.parse((_COMPONENT / "selection.py").read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert "homeassistant" not in imported


# --- one LLM API, and a failed setup cleans up ----------------------------------------


def _init_tree() -> ast.Module:
    return ast.parse((_COMPONENT / "__init__.py").read_text(encoding="utf-8"))


def _function(tree: ast.Module, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in __init__.py")


def _calls(node: ast.AST, attr: str) -> list[ast.Call]:
    return [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call) and (
            (isinstance(call.func, ast.Attribute) and call.func.attr == attr)
            or (isinstance(call.func, ast.Name) and call.func.id == attr)
        )
    ]


def test_the_llm_api_is_registered_once_for_all_entries():
    tree = _init_tree()
    holder = _function(tree, "_async_hold_llm_api")
    registrations = _calls(tree, "async_register_api")
    assert registrations and all(
        any(call is inner for inner in ast.walk(holder)) for call in registrations
    ), "async_register_api must only be called from _async_hold_llm_api"
    # ... and only when no entry registered it yet.
    guard = [node for node in ast.walk(holder) if isinstance(node, ast.If)]
    assert guard and isinstance(guard[0].test, ast.Compare) and isinstance(
        guard[0].test.ops[0], ast.NotIn)
    # The API is built without a coordinator: it picks one per turn.
    [api] = [call for call in _calls(holder, "MurdockLLMApi")]
    assert len(api.args) == 1 and not api.keywords


def test_a_failed_setup_tears_down_what_it_started():
    setup = _function(_init_tree(), "async_setup_entry")
    tries = [node for node in ast.walk(setup) if isinstance(node, ast.Try)]
    outer = [t for t in tries if _calls(t, "async_setup") and t.handlers]
    assert outer, "the coordinator's setup must run inside the try"
    handler = outer[0].handlers[-1]
    assert _calls(handler, "_async_teardown"), "the except branch must tear down"
    assert any(isinstance(node, ast.Raise) for node in ast.walk(handler)), \
        "and re-raise, so Home Assistant still sees the failure"


def test_unload_and_teardown_release_the_api_with_the_last_entry():
    tree = _init_tree()
    assert _calls(_function(tree, "async_unload_entry"), "_async_teardown")
    teardown = _function(tree, "_async_teardown")
    assert _calls(teardown, "async_shutdown")
    assert _calls(teardown, "_async_release_llm_api")
    release = _function(tree, "_async_release_llm_api")
    # It keeps the API while another entry is still there.
    assert any(isinstance(node, ast.Return) for node in ast.walk(release))


# --- Which satellite a device is ---

_LIVING = ("assist_satellite.living", "dev-living", "living-room")
_BED = "assist_satellite.bed"


def test_a_satellite_in_the_options_is_found_by_its_device():
    assert _selection().pick_satellite("dev-living", [_LIVING]) == _LIVING[0]


def test_a_satellite_missing_from_the_options_is_found_by_its_entity():
    pick = _selection().pick_satellite
    assert pick("dev-bed", [_LIVING], own=[_BED], reported={_BED}) == _BED
    # Murdock has not heard anybody there: no satellite it knows.
    assert pick("dev-bed", [_LIVING], own=[_BED], reported={_LIVING[0]}) is None


def test_a_satellite_never_goes_by_its_neighbour():
    """Two satellites in one area, one of them not in the options: the other
    one's voice, and that person's notes, turned up at it."""
    assert _selection().pick_satellite(
        "dev-bed", [_LIVING], own=[_BED], reported={_LIVING[0]}, area_id="living-room") is None


def test_a_device_that_is_no_satellite_goes_by_its_room():
    pick = _selection().pick_satellite
    assert pick("dev-tv", [_LIVING], area_id="living-room") == _LIVING[0]
    assert pick("dev-tv", [_LIVING], area_id="kitchen") is None
    assert pick("dev-tv", [("assist_satellite.old", None, None)]) is None
