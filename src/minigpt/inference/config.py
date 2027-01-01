from typing import Literal, Self

from pydantic import PositiveInt, model_validator

from minigpt.contracts.identity import Contract, Identifier


class RuntimeProfile(Contract):
    profile_id: Identifier
    device: Literal["cpu", "mps"]
    precision: Literal["fp32"]
    context_length: PositiveInt
    generation: Literal["greedy"]
    max_new_tokens: PositiveInt
    timeout_seconds: PositiveInt

    @model_validator(mode="after")
    def check_allowance(self) -> Self:
        if self.max_new_tokens >= self.context_length:
            raise ValueError("Reserve input space in the context")
        return self
