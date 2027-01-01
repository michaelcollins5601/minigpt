"""Adapter ports. A provider observation alone never proves durable training progress."""

from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol

from pydantic import AwareDatetime, NonNegativeFloat, NonNegativeInt, field_validator

from .artifacts import ArtifactRef
from .identity import Contract, Identifier


class Event(Contract):
    run_id: Identifier
    branch_id: Identifier
    task_id: Identifier
    attempt_id: Identifier
    candidate_id: Identifier
    phase: Identifier
    sequence: NonNegativeInt
    timestamp_utc: AwareDatetime
    elapsed_seconds: NonNegativeFloat
    logical_updates: NonNegativeInt
    scored_targets: NonNegativeInt
    artifact: ArtifactRef | None = None

    @field_validator("timestamp_utc")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta():
            raise ValueError("Expected UTC")
        return value.astimezone(UTC)


class ExecutionHandle(Contract):
    execution_id: Identifier
    provider_id: Identifier
    request: ArtifactRef


class Observation(Contract):
    handle: ExecutionHandle
    status: Literal["running", "cancelled", "failed", "succeeded"]
    observed_at: AwareDatetime


class Clock(Protocol):
    def utc_now(self) -> datetime: ...
    def monotonic_seconds(self) -> float: ...


class EventSink(Protocol):
    def append(self, event: Event) -> None: ...
    def flush(self) -> None: ...


class StopSignal(Protocol):
    def is_set(self) -> bool: ...


class ExecutionBackend(Protocol):
    def submit(self, execution_id: str, request: ArtifactRef) -> ExecutionHandle: ...
    def status(self, handle: ExecutionHandle) -> Observation: ...
    def cancel(self, handle: ExecutionHandle) -> Observation: ...
