# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The GPIO frame gate announces its edges as ``gpio_trigger_changed`` events."""
import threading
from types import SimpleNamespace

from api.services.gpio_service import GPIOService


class _RecordingEvents:
    def __init__(self):
        self.published = []

    def publish(self, event_type, keys=None, source="api", data=None):
        self.published.append((event_type, list(keys or []), source, data))


def _service(shm, events=None):
    service = GPIOService.__new__(GPIOService)
    vars(service).update(_shm=shm, _last_attach=0.0, _events=events, _gate_open=True,
                         _gate_lock=threading.Lock())
    return service


def _shm(enabled=True, trigger=False, available=True):
    return SimpleNamespace(available=available, enabled=enabled, trigger=trigger)


class TestGateEvents:
    def test_transparent_states_process_every_frame_and_stay_silent(self):
        events = _RecordingEvents()
        for shm in (None, _shm(available=False), _shm(enabled=False, trigger=False)):
            service = _service(shm, events)
            assert service.should_process_frame() is True
            assert service.should_process_frame() is True
        assert events.published == []

    def test_each_edge_is_published_once(self):
        events = _RecordingEvents()
        shm = _shm(trigger=False)
        service = _service(shm, events)

        # Trigger mode on with the pin low closes the gate.
        assert service.should_process_frame() is False
        assert service.should_process_frame() is False
        # The pin goes high: one rising edge, however many lanes read it.
        shm.trigger = True
        assert service.should_process_frame() is True
        assert service.should_process_frame() is True
        shm.trigger = False
        assert service.should_process_frame() is False

        assert events.published == [
            ("gpio_trigger_changed", [], "gpio", {"active": False}),
            ("gpio_trigger_changed", [], "gpio", {"active": True}),
            ("gpio_trigger_changed", [], "gpio", {"active": False}),
        ]

    def test_leaving_trigger_mode_reopens_the_gate(self):
        events = _RecordingEvents()
        shm = _shm(trigger=False)
        service = _service(shm, events)
        service.should_process_frame()
        shm.enabled = False
        assert service.should_process_frame() is True
        assert events.published[-1][3] == {"active": True}

    def test_without_an_event_service_the_gate_still_works(self):
        shm = _shm(trigger=False)
        service = _service(shm, None)
        assert service.should_process_frame() is False
        shm.trigger = True
        assert service.should_process_frame() is True

    def test_a_failing_bus_does_not_break_the_gate(self):
        class _Broken:
            def publish(self, *args, **kwargs):
                raise RuntimeError("bus down")

        shm = _shm(trigger=False)
        service = _service(shm, _Broken())
        assert service.should_process_frame() is False


class TestUnreadableInput:
    """The agent marks the channel unavailable while it cannot read the pin."""

    def test_a_blocked_gate_opens_without_a_trigger_and_follows_the_recovery(self):
        opened = []
        events = _RecordingEvents()
        shm = _shm(trigger=False)
        service = _service(shm, events)
        service._ledger = SimpleNamespace(open=lambda source: opened.append(source) or 1)
        assert service.should_process_frame() is False
        events.published.clear()

        shm.available = False
        assert service.should_process_frame() is True
        assert events.published == [] and opened == [], "nothing fired"

        shm.available = True
        assert service.should_process_frame() is False
        shm.trigger = True
        assert service.should_process_frame() is True
        assert [data["active"] for *_, data in events.published] == [False, True]
        assert opened == ["gpio"]
