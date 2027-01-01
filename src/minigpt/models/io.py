"""Small CPU reference records. The model emits raw [batch, time, vocab] logits."""

from minigpt.contracts.identity import CompatibilityError, Contract
from minigpt.contracts.inputs import TokenInputs

from .config import ModelConfig


class ModelInput(TokenInputs):
    @classmethod
    def from_tokens(cls, tokens: TokenInputs, config: ModelConfig) -> "ModelInput":
        tokens.check_limits(config.vocab_size, config.context_length)
        return cls(
            input_ids=tokens.input_ids,
            position_ids=tokens.position_ids,
            segment_ids=tokens.segment_ids,
            valid_mask=tokens.valid_mask,
        )


class ModelOutput(Contract):
    logits: tuple[tuple[tuple[float, ...], ...], ...]

    def check_shape(self, inputs: ModelInput, config: ModelConfig) -> None:
        batch, length = inputs.shape
        if len(self.logits) != batch or any(
            len(row) != length or any(len(vec) != config.vocab_size for vec in row)
            for row in self.logits
        ):
            raise CompatibilityError("Expected logits [batch, time, vocab_size]")
