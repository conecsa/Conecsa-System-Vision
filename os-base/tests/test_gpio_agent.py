# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""The trigger poll of the GPIO agent: levels, read faults and recovery."""
import threading
from types import SimpleNamespace

import pytest
from agent import gpio_agent
from agent.gpio_agent import GpioAgent


class _Backend:
    """Reads return ``level``, or raise while it is ``None``."""

    available = True

    def __init__(self):
        self.level = False

    def read(self, _pin):
        if self.level is None:
            raise OSError("read failed")
        return self.level


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(t=100.0)
    monkeypatch.setattr(gpio_agent, "time", SimpleNamespace(monotonic=lambda: now.t))
    return now


@pytest.fixture
def agent():
    agent = GpioAgent.__new__(GpioAgent)
    vars(agent).update(
        _lock=threading.Lock(), _backend=_Backend(), _pin_states={}, _failing_since=None,
        _shm=SimpleNamespace(available=True, enabled=True, trigger=False))
    return agent


def _sample(agent, level):
    agent._backend.level = level
    agent._sample_trigger()
    return agent._shm.available, agent._shm.trigger


@pytest.mark.parametrize("level", [True, False])
def test_a_sustained_fault_invalidates_the_last_level(agent, clock, level):
    assert _sample(agent, level) == (True, level)
    assert _sample(agent, None) == (True, level), "one failed read is a glitch"
    clock.t += gpio_agent._READ_FAIL_LIMIT_S
    assert _sample(agent, None)[0] is False
    assert agent.get_status()["available"] is False
    assert _sample(agent, not level) == (True, not level)
    assert agent.get_status()["available"] is True


def test_separate_glitches_do_not_add_up(agent, clock):
    for _ in range(5):
        _sample(agent, None)
        clock.t += gpio_agent._READ_FAIL_LIMIT_S * 0.8
        assert _sample(agent, True) == (True, True)


def test_the_level_is_published_before_the_channel_is_valid_again(agent, clock):
    order = []

    class _Shm:
        def __init__(self):
            vars(self).update(available=False, enabled=True, trigger=True)

        def __setattr__(self, name, value):
            order.append((name, value))
            vars(self)[name] = value

    agent._shm = _Shm()
    _sample(agent, False)
    assert order == [("trigger", False), ("available", True)]
