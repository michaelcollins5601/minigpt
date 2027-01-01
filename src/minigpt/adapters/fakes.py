"""Deterministic, process-local test doubles. No external storage or jobs."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Literal

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.events import Clock, Event, ExecutionHandle, Observation
from minigpt.contracts.identity import CompatibilityError, content_hash


class FakeClock:
    def __init__(self) -> None:
        self._seconds = 0.0

    def advance(self, seconds: float) -> None:
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Clock requires a finite, nonnegative interval")
        self._seconds += seconds

    def utc_now(self) -> datetime:
        return datetime(2000, 1, 1, tzinfo=UTC) + timedelta(seconds=self._seconds)

    def monotonic_seconds(self) -> float:
        return self._seconds


@dataclass
class FakeEventSink:
    fail_flush: bool = False
    events: list[Event] = field(default_factory=list, init=False)
    _pending: list[Event] = field(default_factory=list, init=False)

    def append(self, event: Event) -> None:
        self._pending.append(event)

    def flush(self) -> None:
        if self.fail_flush:
            raise OSError("Simulated event write failure")
        self.events.extend(self._pending)
        self._pending.clear()


@dataclass
class FakeStopSignal:
    requested: bool = False

    def is_set(self) -> bool:
        return self.requested


class FakeExecutionBackend:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.lose_next_ack = False
        self._jobs: dict[str, Observation] = {}

    def submit(self, execution_id: str, request: ArtifactRef) -> ExecutionHandle:
        existing = self._jobs.get(execution_id)
        if existing:
            if content_hash(request) != content_hash(existing.handle.request):
                raise CompatibilityError("Execution ID already bound to another request")
            return existing.handle
        handle = ExecutionHandle(
            execution_id=execution_id, provider_id=f"fake-{len(self._jobs)}", request=request
        )
        self._jobs[execution_id] = Observation(
            handle=handle, status="running", observed_at=self.clock.utc_now()
        )
        if self.lose_next_ack:
            self.lose_next_ack = False
            raise TimeoutError("Simulated loss of submission acknowledgement")
        return handle

    def status(self, handle: ExecutionHandle) -> Observation:
        observation = self._jobs[handle.execution_id]
        if observation.handle != handle:
            raise CompatibilityError("Stale handle")
        return observation

    def cancel(self, handle: ExecutionHandle) -> Observation:
        return self._finish(handle, "cancelled")

    def complete(self, handle: ExecutionHandle, *, failed: bool = False) -> Observation:
        return self._finish(handle, "failed" if failed else "succeeded")

    def _finish(
        self, handle: ExecutionHandle, status: Literal["failed", "succeeded", "cancelled"]
    ) -> Observation:
        previous = self.status(handle)
        if previous.status != "running":
            return previous
        result = Observation(handle=handle, status=status, observed_at=self.clock.utc_now())
        self._jobs[handle.execution_id] = result
        return result
