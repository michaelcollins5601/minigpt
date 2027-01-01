"""Compose and validate the local M1 fixtures without importing torch or launching work."""

import argparse
from pathlib import Path
from typing import Self

from pydantic import model_validator

from minigpt.contracts.identity import CompatibilityError, Contract, content_hash, load_config
from minigpt.data.release import DataRelease, load_release
from minigpt.engine.config import EvaluationProfile, TrainingProfile
from minigpt.inference.config import RuntimeProfile
from minigpt.models.config import ModelConfig, resolve_model_config


def check_model_data(model: ModelConfig, release: DataRelease) -> None:
    """Check language identity before accepting untyped integer token IDs."""
    if model.context_length != release.context_length:
        raise CompatibilityError("Incompatible context lengths")
    if (
        model.vocab_size != release.vocab_size
        or model.tokenizer_sha256 != release.tokenizer.sha256
        or model.template_sha256 != release.template.sha256
    ):
        raise CompatibilityError("Incompatible vocabulary, tokenizer or template")


class TinyRun(Contract):
    model: ModelConfig
    release: DataRelease
    training: TrainingProfile
    evaluation: EvaluationProfile
    runtime: RuntimeProfile

    @model_validator(mode="after")
    def check_compatibility(self) -> Self:
        if any(
            part.context_length != self.model.context_length
            for part in (self.training, self.evaluation, self.runtime)
        ):
            raise ValueError("Incompatible context lengths")
        check_model_data(self.model, self.release)
        if self.release.provenance != "tiny-synthetic":
            raise ValueError("Expected the synthetic release")
        if (
            self.release.targets_per_update != self.training.targets_per_update
            or self.evaluation.max_targets > self.release.validation_targets
        ):
            raise ValueError("Requested targets incompatible with release")
        return self


def load_tiny(root: Path) -> TinyRun:
    try:
        return TinyRun(
            model=resolve_model_config(root / "models/tiny-base.json", root / "models/tiny.json"),
            release=load_release(root / "data/tiny.json"),
            training=load_config(TrainingProfile, root / "engine/training/tiny.json"),
            evaluation=load_config(EvaluationProfile, root / "engine/evaluation/tiny.json"),
            runtime=load_config(RuntimeProfile, root / "inference/tiny.json"),
        )
    except ValueError as exc:
        raise CompatibilityError(f"Incompatible tiny fixtures: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="?", default=Path("configs"))
    args = parser.parse_args()
    try:
        run = load_tiny(args.configs)
    except (OSError, CompatibilityError) as exc:
        parser.error(str(exc))
    print(f"{run.model.candidate_id} configuration SHA-256 {content_hash(run)}")
    print(f"Verified data release {run.release.release_id}")


if __name__ == "__main__":
    main()
