# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""
GPIO Service — client to the `os-base` hardware agent.

The GPIO hardware (trigger input + output pins) is owned by the `os-base` hardware
agent. The only per-frame hot path is the trigger gate (`should_process_frame`),
which reads the trigger pin level over a shared-memory channel (gpio_shm) — no
gRPC per frame. Output-pin control and config-style ops (enable/status) are
served by the agent's gRPC directly to the api-gateway and do not pass through
this service.

If the agent/SHM is not (yet) available the service is transparent: every frame
is processed, as with GPIO disabled. The same holds while the agent cannot
read the trigger input (it marks the channel unavailable).

Every flip of the effective gate is announced as a ``gpio_trigger_changed``
event (``data.active``): nothing else tells a client that the trigger input
fired, and the Flow detection node emits the inference that follows an edge.
The one exception is a gate opened by a fault: nothing fired, so no event says
so and no trigger is opened.
"""
import logging
import threading
import time

from .gpio_shm import GpioShm

logger = logging.getLogger(__name__)

_ATTACH_RETRY_S = 2.0


class GPIOService:
    """Per-frame trigger gate, backed by the `os-base` hardware agent over SHM."""

    def __init__(self, event_service=None, trigger_ledger=None):
        """``event_service``: the EventService that carries gate edges, if any.
        ``trigger_ledger``: the TriggerLedger a rising edge opens a trigger in."""
        self._ledger = trigger_ledger
        self._shm: GpioShm | None = None
        self._last_attach = 0.0
        self._events = event_service
        # The gate as last seen by any prepare lane; True is the transparent
        # state, so nothing is published until trigger mode closes the gate.
        self._gate_open = True
        self._gate_lock = threading.Lock()
        self._ensure_shm()

    # ── shared-memory attach (lazy; agent creates the segment) ───────────────────

    def _ensure_shm(self) -> "GpioShm | None":
        """Lazily attach to the GPIO SHM channel (the `os-base` hardware agent creates it).

        Returns the handle, or ``None`` while the agent is not up yet, retrying
        no more than once every ``_ATTACH_RETRY_S``.
        """
        if self._shm is not None:
            return self._shm
        now = time.monotonic()
        if now - self._last_attach < _ATTACH_RETRY_S:
            return None
        self._last_attach = now
        try:
            self._shm = GpioShm.attach()
            logger.info("GPIO shared-memory channel attached")
        except OSError:
            self._shm = None  # agent not up yet — retry later
        return self._shm

    # ── frame gate (hot path) ─────────────────────────────────────────────────────

    def should_process_frame(self) -> bool:
        """True if this frame should be processed (the GPIO trigger gate).

        Transparent (always True) when GPIO is unavailable or trigger mode is
        disabled; otherwise mirrors the current trigger pin level.
        """
        shm = self._ensure_shm()
        if shm is None or not shm.available:
            self._note_gate(True, fired=False)
            return True  # transparent: no input to follow
        # Transparent as well while trigger mode is disabled.
        open_ = shm.trigger if shm.enabled else True
        self._note_gate(open_)
        return open_

    def _note_gate(self, open_: bool, fired: bool = True) -> None:
        """Publish ``gpio_trigger_changed`` when the gate flips.

        Called per frame by every prepare lane: the unlocked compare is the
        hot path, the lock and re-check make sure one edge is published once.
        The event carries no keys on purpose — there is no state for clients
        to reconcile (``GpioStatus`` has no input level), and a PLC pulsing
        the pin must not fan out status reads from every screen and node.
        Leaving trigger mode reopens the gate and announces it like a rising
        edge: the frames do start flowing again. ``fired=False`` records an
        opening nothing asked for (the input became unreadable) in silence:
        readers take the event as a trigger.
        """
        if open_ == self._gate_open:
            return
        with self._gate_lock:
            if open_ == self._gate_open:
                return
            self._gate_open = open_
            if not fired:
                return
            data: dict = {"active": open_}
            # A rising edge asks for the next inference: open a trigger before
            # this frame takes its mark, so this very frame can answer it.
            ledger = getattr(self, "_ledger", None)
            if open_ and ledger is not None:
                data["trigger_id"] = ledger.open("gpio")
            if self._events is None:
                return
            try:
                self._events.publish("gpio_trigger_changed", keys=[], source="gpio",
                                     data=data)
            except Exception as exc:  # noqa: BLE001 - never stall stage A on the bus
                logger.debug("gpio_trigger_changed publish failed: %s", exc)
