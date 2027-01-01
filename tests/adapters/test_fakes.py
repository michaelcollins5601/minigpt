import pytest

from minigpt.adapters.fakes import FakeClock, FakeEventSink, FakeExecutionBackend, FakeStopSignal
from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.events import (
    Clock,
    Event,
    EventSink,
    ExecutionBackend,
    Observation,
    StopSignal,
)
from minigpt.contracts.identity import CompatibilityError, canonical_bytes, load_json


def test_ambiguous_submission_recovery(tmp_path):
    store = LocalArtifactStore(tmp_path)
    request = store.publish(store.stage("one", "train-request", b"first"))
    other = store.publish(store.stage("two", "train-request", b"other"))
    clock = FakeClock()
    fake = FakeExecutionBackend(clock)
    backend: ExecutionBackend = fake
    fake.lose_next_ack = True
    with pytest.raises(TimeoutError):
        backend.submit("attempt", request)
    handle = backend.submit("attempt", request)
    assert handle.provider_id == "fake-0"
    assert backend.status(handle).status == "running"
    with pytest.raises(CompatibilityError):
        backend.submit("attempt", other)
    clock.advance(1)
    signal = FakeStopSignal()
    stop: StopSignal = signal
    assert not stop.is_set()
    signal.requested = True
    assert stop.is_set()
    outcome = backend.cancel(handle)
    assert fake.complete(handle) == outcome
    assert outcome.status == "cancelled" and outcome.observed_at == clock.utc_now()
    assert load_json(Observation, canonical_bytes(outcome)) == outcome
    retry = backend.submit("retry", request)
    assert fake.complete(retry, failed=True).status == "failed"


def test_failed_flush_retains_event_for_retry():
    fake = FakeClock()
    clock: Clock = fake
    fake.advance(2.5)
    with pytest.raises(ValueError):
        fake.advance(-1)
    event = Event(
        run_id="run",
        branch_id="tiny",
        candidate_id="tiny-a",
        phase="pt",
        task_id="train",
        attempt_id="first",
        sequence=0,
        timestamp_utc=clock.utc_now(),
        elapsed_seconds=clock.monotonic_seconds(),
        logical_updates=1,
        scored_targets=32,
    )
    fake_sink = FakeEventSink(fail_flush=True)
    sink: EventSink = fake_sink
    sink.append(load_json(Event, canonical_bytes(event)))
    with pytest.raises(OSError):
        sink.flush()
    assert not fake_sink.events
    fake_sink.fail_flush = False
    sink.flush()
    sink.flush()
    assert fake_sink.events == [event]
