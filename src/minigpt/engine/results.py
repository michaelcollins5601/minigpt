"""Accepted PT progress and immutable per-model validation evidence."""

from hashlib import sha256
from typing import Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import Contract, Identifier, canonical_bytes

from .requests import EvaluationRequest, TrainRequest

Status = Literal["completed", "paused", "failed", "cancelled"]


class TrainResult(Contract):
    request: TrainRequest
    status: Status
    reason: str | None = None
    total_scored_targets: NonNegativeInt
    durable_scored_targets: NonNegativeInt
    checkpoint: ArtifactRef | None = None
    cursor: ArtifactRef | None = None
    pending_measurements: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def validate_progress(self) -> Self:
        start, target = self.request.start_scored_targets, self.request.target_scored_targets
        durable, total = self.durable_scored_targets, self.total_scored_targets
        if not start <= durable <= total <= target:
            raise ValueError("Progress falls outside the request or exceeds accepted work")
        step = self.request.profile.targets_per_update
        if durable % step or total % step:
            raise ValueError("Progress must end at a logical update boundary")
        if self.status == "completed" and durable != target:
            raise ValueError("Completion requires a durable target checkpoint")
        if durable or self.checkpoint or self.cursor:
            if self.checkpoint is None or self.checkpoint.kind != "checkpoint":
                raise ValueError("Expected a checkpoint for durable progress")
            if self.cursor is None or self.cursor.kind != "cursor":
                raise ValueError("Expected the corresponding committed cursor")
        return self


class MeasurementReport(Contract):
    """The tiny validation sample has one source and one planned target count."""

    request: EvaluationRequest
    scored_targets: NonNegativeInt
    failed_targets: NonNegativeInt
    missing_targets: NonNegativeInt
    nll_sum_nats: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        if (
            self.scored_targets + self.failed_targets + self.missing_targets
            != self.request.profile.max_targets
        ):
            raise ValueError("All planned validation targets must be accounted for")
        if not self.scored_targets and self.nll_sum_nats:
            raise ValueError("Cannot report loss without scored targets")
        return self

    @property
    def complete(self) -> bool:
        return self.failed_targets == self.missing_targets == 0


class EvaluationResult(Contract):
    status: Status
    reason: str | None = None
    measurement: MeasurementReport
    report: ArtifactRef | None = None

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.status == "completed" and (not self.measurement.complete or self.report is None):
            raise ValueError("Completion requires full coverage and a published report")
        if self.report is not None:
            raw = canonical_bytes(self.measurement)
            if (
                self.report.kind != "measurement-report"
                or self.report.sha256 != sha256(raw).hexdigest()
                or self.report.size_bytes != len(raw)
            ):
                raise ValueError("Report reference does not match measured evidence")
        return self
