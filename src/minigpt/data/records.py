"""Versioned inputs and outcomes for the synthetic preparation pass."""

from typing import Literal

from minigpt.contracts.identity import Contract, Digest, Identifier, content_hash
from minigpt.contracts.messages import Message

from .loading import Phase

Split = Literal["train", "validation", "heldout"]


class Turn(Contract):
    speaker: str
    text: str


class Location(Contract):
    source_id: Identifier
    revision: Identifier
    row_id: Identifier
    split: Split

    @property
    def record_id(self) -> str:
        return content_hash(self)


class RawRecord(Contract):
    location: Location
    # Shared article, story, tree or exercise lineage. Globally scoped in this fixture.
    family_id: Identifier | None = None
    text: str | None = None
    turns: tuple[Turn, ...] = ()
    speakers: tuple[str, str] = ("user", "assistant")


class Record(Contract):
    location: Location
    group_id: Digest
    text: str | None
    messages: tuple[Message, ...]
    content_digest: Digest

    @property
    def source_id(self) -> str:
        return self.location.source_id

    @property
    def record_id(self) -> str:
        return self.location.record_id

    @property
    def phase(self) -> Phase:
        return "pt" if self.text is not None else "sft"


class Exclusion(Contract):
    location: Location
    reason: Literal["empty", "format", "roles", "control", "reserved", "duplicate"]
    group_id: Digest | None = None


class Corpus(Contract):
    """Local staging result. Never publish this object with a training release."""

    records: tuple[Record, ...]
    excluded: tuple[Exclusion, ...]

    def select(self, phase: Phase, split: Split) -> tuple[Record, ...]:
        return tuple(
            row for row in self.records if row.phase == phase and row.location.split == split
        )
