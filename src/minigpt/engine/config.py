"""Separate synthetic PT and held-out loss profiles for the CPU reference path."""

from typing import Literal

from pydantic import Field, PositiveInt

from minigpt.contracts.identity import Contract, Identifier


class _Profile(Contract):
    profile_id: Identifier
    context_length: PositiveInt
    precision: Literal["fp32"]


class TrainingProfile(_Profile):
    phase: Literal["pt"]
    split: Literal["train"]
    targets_per_update: PositiveInt
    schedule: Literal["constant-v1"]
    learning_rate: float = Field(gt=0, allow_inf_nan=False)
    save_every_updates: PositiveInt
    evaluate_every_updates: PositiveInt


class EvaluationProfile(_Profile):
    split: Literal["validation"]
    max_targets: PositiveInt
    reducer: Literal["pooled-nll-v1"]
