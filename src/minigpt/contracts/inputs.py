"""Small, immutable [batch, time] fixtures shared by data and model contracts."""

from typing import Self

from pydantic import model_validator

from .identity import CompatibilityError, Contract

IntRows = tuple[tuple[int, ...], ...]
BoolRows = tuple[tuple[bool, ...], ...]


class TokenInputs(Contract):
    """An uncached window. Segment numbers index the source list for each row."""

    input_ids: IntRows
    position_ids: IntRows
    segment_ids: IntRows
    valid_mask: BoolRows

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.input_ids), len(self.input_ids[0])

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        if not self.input_ids or not self.input_ids[0]:
            raise ValueError("inputs require at least one row and one position")
        width = len(self.input_ids[0])
        for rows in zip(
            self.input_ids, self.position_ids, self.segment_ids, self.valid_mask, strict=True
        ):
            if any(len(row) != width for row in rows):
                raise ValueError("input fields must all have shape [batch, time]")
            tokens, positions, segments, valid = rows
            if not valid[0]:
                raise ValueError("each row must start with a valid token")
            for i, token in enumerate(tokens):
                if not valid[i]:
                    if (token, positions[i], segments[i]) != (0, 0, -1):
                        raise ValueError("padding must have token 0, position 0 and segment -1")
                    continue
                if token < 1 or (i > 0 and not valid[i - 1]):
                    raise ValueError(
                        "valid tokens must be positive and padding must be on the right"
                    )
                new_segment = i == 0 or segments[i] != segments[i - 1]
                expected_segment = 0 if i == 0 else segments[i - 1] + int(new_segment)
                expected_position = 0 if new_segment else positions[i - 1] + 1
                if (segments[i], positions[i]) != (expected_segment, expected_position):
                    raise ValueError("segments must be consecutive and reset positions to zero")
        return self

    def check_limits(self, vocab_size: int, context_length: int) -> None:
        if self.shape[1] > context_length:
            raise CompatibilityError("window exceeds context length")
        if any(max(row) >= vocab_size for row in self.input_ids):
            raise CompatibilityError("input ID outside vocabulary")
