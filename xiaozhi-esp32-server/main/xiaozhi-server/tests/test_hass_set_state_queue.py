"""Transport commands for a speaker go to the HA Youtube player that keeps its queue.

Run: services/.venv-xiaozhi/bin/python tests/test_hass_set_state_queue.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plugins_func.functions import hass_set_state as hs

STATES = [
    {"entity_id": "media_player.kitchen_audio", "state": "playing", "attributes": {}},
    {"entity_id": "media_player.pytube_kitchen", "state": "playing",
     "attributes": {"target": "media_player.kitchen_audio", "shuffle": True}},
    {"entity_id": "media_player.living_room_tv", "state": "playing", "attributes": {}},
]


class _Response:
    status_code = 200

    def __init__(self, payload=None):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _sent(entity_id, state_type):
    posted = []
    saved = (hs.requests.get, hs.requests.post, hs.initialize_hass_handler, hs._get_allowed_entity_ids)
    hs.requests.get = lambda url, **kw: _Response(STATES)
    hs.requests.post = lambda url, json=None, **kw: posted.append((url.split("/api/services/")[1], json)) or _Response()
    hs.initialize_hass_handler = lambda conn: {"base_url": "http://ha", "api_key": "k"}
    hs._get_allowed_entity_ids = lambda conn: None
    try:
        ok, _ = hs.handle_hass_set_state(object(), entity_id, {"type": state_type})
    finally:
        hs.requests.get, hs.requests.post, hs.initialize_hass_handler, hs._get_allowed_entity_ids = saved
    assert ok
    [call] = posted
    return call


def test_pausing_a_speaker_pauses_the_player_that_keeps_its_queue():
    assert _sent("media_player.kitchen_audio", "pause") == (
        "media_player/media_pause", {"entity_id": "media_player.pytube_kitchen"})


def test_next_previous_and_continue_go_to_the_queue_too():
    assert _sent("media_player.kitchen_audio", "next_track")[0] == "media_player/media_next_track"
    assert _sent("media_player.kitchen_audio", "previous_track")[0] == "media_player/media_previous_track"
    assert _sent("media_player.kitchen_audio", "continue") == (
        "media_player/media_play", {"entity_id": "media_player.pytube_kitchen"})


def test_shuffle_toggles_the_queues_shuffle():
    assert _sent("media_player.kitchen_audio", "shuffle_toggle") == (
        "media_player/shuffle_set", {"entity_id": "media_player.pytube_kitchen", "shuffle": False})


def test_a_player_no_queue_targets_is_driven_itself():
    assert _sent("media_player.living_room_tv", "pause") == (
        "media_player/media_pause", {"entity_id": "media_player.living_room_tv"})


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
