"""Operations bind one immutable recipe, model configuration and data release."""

from typing import Literal, Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import Contract, Digest, Identifier, content_hash

from .config import EvaluationProfile, TrainingProfile


class _Request(Contract):
    request_id: Identifier
    run_id: Identifier
    branch_id: Identifier
    attempt_id: Identifier
    code_id: Identifier
    environment_id: Identifier
    namespace: Identifier
    timeout_seconds: PositiveInt
    model_config_ref: ArtifactRef
    data_release: ArtifactRef
    recipe_hash: Digest
    profile: TrainingProfile | EvaluationProfile

    @model_validator(mode="after")
    def validate_inputs(self) -> Self:
        if self.model_config_ref.kind != "model-config" or self.data_release.kind != "data-release":
            raise ValueError("Expected model-config and data-release references")
        if self.recipe_hash != content_hash(self.profile):
            raise ValueError("Resolved profile does not match recipe_hash")
        return self


class TrainRequest(_Request):
    profile: TrainingProfile
    stream_id: Identifier
    start_mode: Literal["fresh", "resume"]
    parent_checkpoint: ArtifactRef | None = None
    start_scored_targets: NonNegativeInt = 0
    target_scored_targets: PositiveInt

    @model_validator(mode="after")
    def validate_start(self) -> Self:
        if self.start_mode == "fresh":
            if self.parent_checkpoint or self.start_scored_targets:
                raise ValueError("Fresh PT must start at zero without a checkpoint")
        elif self.parent_checkpoint is None or self.parent_checkpoint.kind != "checkpoint":
            raise ValueError("Resume requires a checkpoint reference")
        if self.target_scored_targets < self.start_scored_targets:
            raise ValueError("Target precedes the starting cursor")
        for value in (self.start_scored_targets, self.target_scored_targets):
            if value % self.profile.targets_per_update:
                raise ValueError("Expected a whole logical update boundary")
        return self


class EvaluationRequest(_Request):
    profile: EvaluationProfile
    state: ArtifactRef
    task_list_hash: Digest

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.state.kind not in ("checkpoint", "weights"):
            raise ValueError("Evaluation requires a checkpoint or weights")
        return self
