from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import canonical_bytes, content_hash, load_config, load_json
from minigpt.engine.config import EvaluationProfile, TrainingProfile
from minigpt.engine.requests import EvaluationRequest, TrainRequest
from minigpt.engine.results import EvaluationResult, MeasurementReport, TrainResult

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "engine"


def ref(kind: str, raw: bytes = b"x") -> ArtifactRef:
    return ArtifactRef(
        kind=kind,
        artifact_id=f"tiny-{kind}",
        sha256=sha256(raw).hexdigest(),
        size_bytes=len(raw),
        uri=f"file:///fixtures/{kind}",
    )


@pytest.fixture
def envelope():
    return dict(
        request_id="tiny-request",
        run_id="tiny-run",
        branch_id="tiny-branch",
        attempt_id="attempt-1",
        code_id="sample-revision",
        environment_id="cpu-reference",
        namespace="tiny",
        timeout_seconds=30,
        model_config_ref=ref("model-config"),
        data_release=ref("data-release"),
    )


def test_bounded_train_request_and_resume(envelope):
    profile = load_config(TrainingProfile, CONFIGS / "training/tiny.json")
    fields = dict(**envelope, profile=profile, recipe_hash=content_hash(profile), stream_id="train")
    request = TrainRequest(**fields, start_mode="fresh", target_scored_targets=64)
    assert (
        request.target_scored_targets == profile.evaluate_every_updates * profile.targets_per_update
    )
    result = TrainResult(
        request=request,
        status="completed",
        total_scored_targets=64,
        durable_scored_targets=64,
        checkpoint=ref("checkpoint"),
        cursor=ref("cursor"),
        pending_measurements=("tiny-validation",),
    )
    assert load_json(TrainResult, canonical_bytes(result)) == result
    resumed = TrainRequest(
        **(fields | {"attempt_id": "attempt-2"}),
        start_mode="resume",
        parent_checkpoint=result.checkpoint,
        start_scored_targets=64,
        target_scored_targets=64,
    )
    assert resumed.start_scored_targets == result.durable_scored_targets
    for override in (
        {"start_mode": "resume"},
        {"parent_checkpoint": ref("checkpoint")},
        {"target_scored_targets": 31},
        {"recipe_hash": "2" * 64},
        {"data_release": ref("weights")},
    ):
        with pytest.raises(ValidationError):
            TrainRequest.model_validate(request.model_dump() | override)
    for override in (
        {"checkpoint": None},
        {"total_scored_targets": 0},
        {"durable_scored_targets": 96},
    ):
        with pytest.raises(ValidationError):
            TrainResult.model_validate(result.model_dump() | override)


def test_stop_before_first_save_keeps_accepted_and_durable_counts_separate(envelope):
    profile = load_config(TrainingProfile, CONFIGS / "training/tiny.json")
    request = TrainRequest(
        **envelope,
        profile=profile,
        recipe_hash=content_hash(profile),
        stream_id="train",
        start_mode="fresh",
        target_scored_targets=32,
    )
    result = TrainResult(
        request=request,
        status="failed",
        reason="checkpoint publication failed",
        total_scored_targets=32,
        durable_scored_targets=0,
    )
    assert result.checkpoint is None
    with pytest.raises(ValidationError, match="durable target checkpoint"):
        TrainResult.model_validate(result.model_dump() | {"status": "completed"})


def test_validation_coverage_and_state(envelope):
    profile = load_config(EvaluationProfile, CONFIGS / "evaluation/tiny.json")
    request = EvaluationRequest(
        **envelope,
        profile=profile,
        recipe_hash=content_hash(profile),
        state=ref("weights"),
        task_list_hash="3" * 64,
    )
    report = MeasurementReport(
        request=request, scored_targets=32, nll_sum_nats=12.0, failed_targets=0, missing_targets=0
    )
    result = EvaluationResult(
        measurement=report,
        report=ref("measurement-report", canonical_bytes(report)),
        status="completed",
    )
    assert report.complete
    assert load_json(EvaluationResult, canonical_bytes(result)) == result
    with pytest.raises(ValidationError):
        MeasurementReport.model_validate(report.model_dump() | {"scored_targets": 30})
    partial = MeasurementReport(
        request=request, scored_targets=30, nll_sum_nats=11.0, failed_targets=1, missing_targets=1
    )
    assert not partial.complete
    with pytest.raises(ValidationError, match="full coverage"):
        EvaluationResult(measurement=partial, report=result.report, status="completed")
    with pytest.raises(ValidationError, match="measured evidence"):
        EvaluationResult(measurement=partial, report=result.report, status="failed")
    with pytest.raises(ValidationError):
        EvaluationProfile.model_validate(profile.model_dump() | {"split": "test"})
