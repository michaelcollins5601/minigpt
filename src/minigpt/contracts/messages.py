"""Values shared by data, token generation and the text-facing runtime."""

from typing import Literal, Self

from pydantic import Field, NonNegativeInt, model_validator

from .identity import Contract


class Message(Contract):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1)


class GenerationResult(Contract):
    generated_ids: tuple[NonNegativeInt, ...]
    reason: Literal[
        "end",
        "eos",
        "length",
        "cancelled",
        "invalid_input",
        "numerical_error",
        "resource_error",
        "failed",
    ]

    @model_validator(mode="after")
    def check_termination(self) -> Self:
        stop = {"end": 5, "eos": 2}.get(self.reason)
        if stop is not None and self.generated_ids[-1:] != (stop,):
            raise ValueError("Generated IDs must include the terminating token")
        content = self.generated_ids if stop is None else self.generated_ids[:-1]
        if any(token < 6 for token in content):
            raise ValueError("Control token inside generated text")
        return self
