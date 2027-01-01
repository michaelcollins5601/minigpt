"""The adapter passes resolved completed pairs followed by the current prompt."""

from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from minigpt.contracts.identity import CompatibilityError, Contract, Digest, Identifier
from minigpt.contracts.messages import GenerationResult, Message

from .config import RuntimeProfile


class PreparedReply(Contract):
    request_id: Identifier
    bundle_id: Digest
    tokenizer_sha256: Digest
    template_sha256: Digest
    messages: tuple[Message, ...]
    input_ids: tuple[PositiveInt, ...]
    position_ids: tuple[NonNegativeInt, ...]
    runtime: RuntimeProfile

    @model_validator(mode="after")
    def check_context(self) -> Self:
        if len(self.messages) % 2 != 1 or any(
            msg.role != ("assistant" if i % 2 else "user") for i, msg in enumerate(self.messages)
        ):
            raise ValueError("Expected completed pairs and one current user prompt")
        if self.input_ids[:2] != (1, 3) or self.input_ids[-2:] != (5, 4):
            raise ValueError("Expected BOS USER ... END ASSISTANT")
        if self.position_ids != tuple(range(len(self.input_ids))):
            raise ValueError("Expected consecutive positions")
        if len(self.input_ids) + self.runtime.max_new_tokens > self.runtime.context_length:
            raise ValueError("Reply would exceed the context")
        return self


class TextDelta(Contract):
    kind: Literal["text_delta"] = "text_delta"
    request_id: Identifier
    text: str = Field(min_length=1)


class ReplyResult(Contract):
    kind: Literal["terminal"] = "terminal"
    request_id: Identifier
    bundle_id: Digest
    input_count: PositiveInt
    generation: GenerationResult
    delivered_text: str
    diagnostic_code: Identifier | None = None


ReplyEvent = TextDelta | ReplyResult


def check_stream(prepared: PreparedReply, events: tuple[ReplyEvent, ...]) -> ReplyResult:
    """Fixture check for ordered additive text followed by exactly one terminal result."""
    if not events or not isinstance(events[-1], ReplyResult):
        raise CompatibilityError("Missing terminal result")
    result = events[-1]
    if any(e.request_id != prepared.request_id for e in events):
        raise CompatibilityError("Mixed request IDs")
    if any(isinstance(e, ReplyResult) for e in events[:-1]):
        raise CompatibilityError("Event after terminal result")
    if result.delivered_text != "".join(e.text for e in events if isinstance(e, TextDelta)):
        raise CompatibilityError("Terminal text differs from delivered text")
    if result.bundle_id != prepared.bundle_id or result.input_count != len(prepared.input_ids):
        raise CompatibilityError("Stale result")
    if len(result.generation.generated_ids) > prepared.runtime.max_new_tokens:
        raise CompatibilityError("Output exceeds reservation")
    return result
