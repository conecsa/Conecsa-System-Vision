# SPDX-FileCopyrightText: 2026 Conecsa
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Long-lived streams take a slot; short requests keep their threads."""
import pytest
from flask import Flask
from gateway import stream_slots
from gateway.controllers import api_bp, streams
from gateway.stream_slots import StreamSlots, stream_capacity, stream_response


class TestCapacity:
    def test_the_documented_default_leaves_eight_threads_for_short_requests(self):
        assert stream_capacity(32, 8) == 24

    def test_at_least_one_stream_and_one_free_thread_from_two_threads_up(self):
        assert stream_capacity(8, 8) == 1
        assert stream_capacity(4, 100) == 1
        assert stream_capacity(8, 0) == 7
        assert stream_capacity(2, 1) == 1

    def test_a_single_thread_serves_no_stream_at_all(self):
        # One stream would pin the only thread and starve every request.
        assert stream_capacity(1, 8) == 0
        assert stream_capacity(1, 0) == 0
        assert stream_capacity(0, 0) == 0
        assert not StreamSlots(stream_capacity(1, 8)).acquire()


@pytest.fixture
def slots(monkeypatch):
    slots = StreamSlots(2)
    monkeypatch.setattr(stream_slots, "slots", slots)
    return slots


@pytest.fixture
def ctx():
    with Flask(__name__).test_request_context():
        yield


def _forever():
    while True:
        yield b"x"


class TestSlots:
    def test_a_stream_holds_a_slot_until_it_is_closed(self, slots, ctx):
        resp = stream_response(_forever, "text/event-stream")
        assert resp.status_code == 200 and slots.open == 1
        body = iter(resp.response)
        assert next(body) == b"x"
        resp.close()
        assert slots.open == 0

    def test_a_stream_beyond_the_cap_is_refused_at_once(self, slots, ctx):
        held = [stream_response(_forever, "text/event-stream") for _ in range(2)]
        called = []
        refused = stream_response(lambda: called.append(1) or _forever(), "text/event-stream")
        assert refused.status_code == 503
        assert refused.headers["Retry-After"] == str(stream_slots.RETRY_AFTER_S)
        assert called == [], "the generator of a refused stream is never built"
        assert slots.open == 2
        held[0].close()
        assert stream_response(_forever, "text/event-stream").status_code == 200

    def test_a_stream_that_was_never_read_still_frees_its_slot(self, slots, ctx):
        # The client went away before the first byte: the server only closes.
        resp = stream_response(_forever, "text/event-stream")
        resp.close()
        resp.close()  # and closing twice frees it once
        assert slots.open == 0

    def test_a_stream_that_ends_or_fails_frees_its_slot(self, slots, ctx):
        def short():
            yield b"only"

        def broken():
            yield b"first"
            raise RuntimeError("ring gone")

        assert list(stream_response(short, "text/event-stream").response) == [b"only"]
        assert slots.open == 0
        body = iter(stream_response(broken, "text/event-stream").response)
        assert next(body) == b"first"
        with pytest.raises(RuntimeError):
            next(body)
        assert slots.open == 0

    def test_a_generator_that_cannot_be_built_frees_its_slot(self, slots, ctx):
        def boom():
            raise RuntimeError("no ring")

        with pytest.raises(RuntimeError):
            stream_response(boom, "text/event-stream")
        assert slots.open == 0

    def test_headers_are_set_on_the_stream(self, slots, ctx):
        resp = stream_response(_forever, "text/event-stream", {"Cache-Control": "no-cache"})
        assert resp.headers["Cache-Control"] == "no-cache"
        resp.close()


class _QuietEvents:
    _version = 1

    def snapshot(self):
        return 1, {"type": "state_snapshot", "version": 1}

    def stats_snapshot(self):
        return 1, {"fps": 0.0}

    def wait_for_changes(self, last_version, last_stats_version, timeout):
        return last_version, [], last_stats_version, None, False


class TestTheMaximumStreamWorkload:
    """With every stream slot taken — the documented worst case — one more
    stream is turned away and the routes that end are still answered."""

    def test_saturated_streams_do_not_block_short_requests(self, monkeypatch):
        capacity = stream_capacity(32, 8)
        slots = StreamSlots(capacity)
        monkeypatch.setattr(stream_slots, "slots", slots)
        monkeypatch.setattr(streams, "event_service", _QuietEvents())
        app = Flask(__name__)
        app.register_blueprint(api_bp)
        client = app.test_client()

        open_streams = []
        for index in range(capacity):
            path = "/api/v1/events/stream" if index % 2 else "/api/v1/stats/stream"
            resp = client.get(path, buffered=False)
            assert resp.status_code == 200
            open_streams.append(resp)
        assert slots.open == capacity == 24

        refused = client.get("/api/v1/events/stream", buffered=False)
        assert refused.status_code == 503 and refused.headers["Retry-After"]
        refused.close()
        assert slots.open == capacity, "a refused stream holds nothing"

        # A short request needs no slot: it is not counted against the cap.
        assert stream_slots.slots.acquire() is False
        assert client.get("/api/v1/does-not-exist").status_code == 404

        for resp in open_streams:
            resp.close()
        assert slots.open == 0
