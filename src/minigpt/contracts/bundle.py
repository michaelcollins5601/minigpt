"""Engine export and inference share this schema without importing each other."""

from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from .artifacts import ArtifactRef
from .identity import Contract, Digest, Identifier, content_hash


class ReferenceFixture(Contract):
    input_ids: tuple[PositiveInt, ...] = Field(min_length=1)
    # Full next-token reference vector, evaluated on CPU FP32.
    next_logits: tuple[float, ...]
    greedy_id: NonNegativeInt
    atol: float = Field(gt=0)
    rtol: float = Field(gt=0)


class InferenceBundle(Contract):
    architecture_id: Identifier
    candidate_id: Identifier
    loader_id: Identifier
    environment_id: Identifier
    parent_checkpoint_sha256: Digest
    config: ArtifactRef
    weights: ArtifactRef
    weights_format: Literal["safetensors"]
    dtype: Literal["fp32"]
    unique_parameters: PositiveInt
    tokenizer: ArtifactRef
    template: ArtifactRef
    runtime: ArtifactRef
    reference: ReferenceFixture

    @property
    def bundle_id(self) -> Digest:
        return content_hash(self)

    @model_validator(mode="after")
    def check_contents(self) -> Self:
        artifacts = (self.config, self.weights, self.tokenizer, self.template, self.runtime)
        kinds = ("model-config", "weights", "tokenizer", "template", "runtime")
        if tuple(ref.kind for ref in artifacts) != kinds:
            raise ValueError("Invalid bundle artifact kinds")
        if len({ref.artifact_id for ref in artifacts}) != len(artifacts):
            raise ValueError("Duplicate artifact ID in bundle")
        if self.parent_checkpoint_sha256 not in self.weights.parents:
            raise ValueError("Weights do not reference the parent checkpoint")
        return self
