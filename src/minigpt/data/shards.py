"""Small local uint16 shards. Index order defines the train and validation record IDs."""

from pathlib import Path
from struct import iter_unpack, pack
from typing import Literal

from pydantic import PositiveInt

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Digest,
    Identifier,
    load_config,
)


class Entry(Contract):
    source_id: Identifier
    record_id: Identifier
    group_id: Identifier
    tokens: PositiveInt


class SplitIndex(Contract):
    phase: Literal["pt", "sft"]
    tokenizer_sha256: Digest
    template_sha256: Digest
    shard: ArtifactRef
    train: tuple[Entry, ...]
    validation: tuple[Entry, ...]

    def verify(self, root: Path, tokenizer: Digest, template: Digest) -> None:
        if self.tokenizer_sha256 != tokenizer or self.template_sha256 != template:
            raise CompatibilityError("shard tokenizer or template mismatch")
        records = self.train + self.validation
        if (
            not self.train
            or not self.validation
            or len({(e.source_id, e.record_id) for e in records}) != len(records)
        ):
            raise CompatibilityError("empty split or duplicate record")
        if {e.group_id for e in self.train}.intersection(e.group_id for e in self.validation):
            raise CompatibilityError("training and validation groups overlap")
        if self.shard.kind != "tokens" or self.shard.size_bytes != 2 * sum(
            e.tokens for e in records
        ):
            raise CompatibilityError("invalid token shard index")
        self.shard.verify_local(root)


def load_index(root: Path, splits: ArtifactRef, tokenizer: Digest, template: Digest) -> SplitIndex:
    index = load_config(SplitIndex, root / splits.uri)
    index.verify(root, tokenizer, template)
    return index


def serialize(tokens: tuple[int, ...], vocab_size: int) -> bytes:
    if not tokens or min(tokens) < 1 or max(tokens) >= vocab_size:
        raise CompatibilityError("invalid shard token")
    return pack(f"<{len(tokens)}H", *tokens)


def deserialize(payload: bytes, vocab_size: int) -> tuple[int, ...]:
    tokens = tuple(t[0] for t in iter_unpack("<H", payload))
    if min(tokens) < 1 or max(tokens) >= vocab_size:
        raise CompatibilityError("invalid shard token")
    return tokens
