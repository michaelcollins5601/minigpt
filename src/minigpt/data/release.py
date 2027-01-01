"""Immutable data release metadata. Referenced files are relative to the manifest."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveInt, model_validator

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Digest,
    Identifier,
    content_hash,
    load_config,
)

from .shards import load_index


class TinyStreamPlan(Contract):
    phase: Literal["pt"]
    train_updates: tuple[tuple[Identifier, ...], ...]
    validation: tuple[Identifier, ...]
    targets_per_document: PositiveInt

    def check_counts(self, release: "DataRelease") -> None:
        docs = tuple(doc for update in self.train_updates for doc in update)
        if set(docs).intersection(self.validation):
            raise CompatibilityError("Overlapping train and validation groups")
        if (
            len(docs) * self.targets_per_document != release.train_targets
            or len(self.validation) * self.targets_per_document != release.validation_targets
            or any(
                len(update) * self.targets_per_document != release.targets_per_update
                for update in self.train_updates
            )
        ):
            raise CompatibilityError("Release counts do not match the stream plan")


class DataRelease(Contract):
    provenance: Identifier
    vocab_size: int = Field(ge=262, le=65536)  # Six controls, byte alphabet, optional merges.
    context_length: PositiveInt
    targets_per_update: PositiveInt
    train_targets: PositiveInt
    validation_targets: PositiveInt
    tokenizer: ArtifactRef
    template: ArtifactRef
    splits: ArtifactRef
    stream_plan: ArtifactRef

    @property
    def release_id(self) -> Digest:
        return content_hash(self)

    @property
    def artifacts(self) -> tuple[ArtifactRef, ...]:
        return self.tokenizer, self.template, self.splits, self.stream_plan

    @model_validator(mode="after")
    def validate_artifacts(self) -> Self:
        if tuple(ref.kind for ref in self.artifacts) != (
            "tokenizer",
            "template",
            "splits",
            "stream_plan",
        ):
            raise ValueError("invalid artifact kind for data release")
        if len({ref.artifact_id for ref in self.artifacts}) != len(self.artifacts):
            raise ValueError("data release must reference distinct artifact IDs")
        return self


def load_release(path: Path) -> DataRelease:
    """Open a local release only after checking every payload against its manifest."""
    release = load_config(DataRelease, path)
    for ref in release.artifacts:
        ref.verify_local(path.parent)
    if release.provenance == "tiny-synthetic":
        plan = load_config(TinyStreamPlan, path.parent / release.stream_plan.uri)
        plan.check_counts(release)
    elif release.provenance == "synthetic-shards-v1":
        load_index(path.parent, release.splits, release.tokenizer.sha256, release.template.sha256)
    return release
