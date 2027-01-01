"""Content-only byte codecs. Structural IDs are inserted outside the tokenizer."""

import hashlib
import json
from collections.abc import Iterable
from typing import Literal

import tokenizers
from pydantic import Field
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Digest,
    canonical_bytes,
    load_json,
)

from .records import Corpus, Record

PAD, BOS, EOS, USER, ASSISTANT, END = range(6)
OFFSET = 6
SPECIAL = dict(pad=PAD, bos=BOS, eos=EOS, user=USER, assistant=ASSISTANT, end=END)


# The M1 manifest identifies the original bytes, including whitespace.
_TINY_BYTES = b"""{
  "schema_version": 1,
  "codec": "tiny-bytes-v1",
  "vocab_size": 262,
  "byte_offset": 6,
  "special_ids": {"pad": 0, "bos": 1, "eos": 2, "user": 3, "assistant": 4, "end": 5}
}
"""


class _Fit(Contract):
    library_version: str
    sample_sha256: Digest
    requested_size: int = Field(ge=262, le=65536)
    min_frequency: Literal[2] = 2
    alphabet: tuple[str, ...]
    merges: tuple[tuple[str, str], ...]


class _Spec(Contract):
    codec: Literal["tiny-bytes-v1", "fixture-bpe-v1"]
    vocab_size: int = Field(ge=262, le=65536)
    byte_offset: int
    special_ids: dict[str, int]
    fit: _Fit | None = None


def _new_tokenizer(model: models.BPE) -> Tokenizer:
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def _sample_digest(sample: list[Record]) -> str:
    digest = hashlib.sha256()
    for row in sample:
        digest.update(canonical_bytes(row))
    return digest.hexdigest()


class Codec:
    """A content vocabulary shifted up by six, with no tokenizer-level special strings."""

    def __init__(self, spec: _Spec, tokenizer: Tokenizer | None) -> None:
        self._spec = spec
        self._tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return self._spec.vocab_size

    @property
    def is_tiny(self) -> bool:
        return self._spec.codec == "tiny-bytes-v1"

    @classmethod
    def tiny(cls) -> "Codec":
        return cls(load_json(_Spec, _TINY_BYTES), None)

    @classmethod
    def fit(cls, corpus: Corpus, *, vocab_size: int = 280) -> "Codec":
        """Fit only PT training text. A small corpus can run out of eligible merges."""
        if not 262 <= vocab_size <= 65536:
            raise ValueError("vocabulary must cover all bytes and fit uint16")
        sample = sorted(corpus.select("pt", "train"), key=lambda x: x.record_id)
        if not sample:
            raise ValueError("no PT training data")
        tokenizer = _new_tokenizer(models.BPE())
        tokenizer.train_from_iterator(
            (row.text for row in sample if row.text is not None),
            trainer=trainers.BpeTrainer(
                vocab_size=vocab_size - OFFSET,
                min_frequency=2,
                show_progress=False,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            ),
        )
        # Persist only learned content. The versioned recipe owns all tokenizer behavior.
        model = json.loads(tokenizer.to_str())["model"]
        fit = _Fit(
            library_version=tokenizers.__version__,
            sample_sha256=_sample_digest(sample),
            requested_size=vocab_size,
            alphabet=tuple(sorted(model["vocab"], key=model["vocab"].get)[:256]),
            merges=tuple((a, b) for a, b in model["merges"]),
        )
        spec = _Spec(
            codec="fixture-bpe-v1",
            vocab_size=tokenizer.get_vocab_size() + OFFSET,
            byte_offset=OFFSET,
            special_ids=SPECIAL,
            fit=fit,
        )
        return cls(spec, tokenizer)

    def check_corpus(self, corpus: Corpus) -> None:
        fit = self._spec.fit
        if fit is not None:
            sample = sorted(corpus.select("pt", "train"), key=lambda r: r.record_id)
            if _sample_digest(sample) != fit.sample_sha256:
                raise CompatibilityError("tokenizer was fitted on a different training sample")

    def to_bytes(self) -> bytes:
        return _TINY_BYTES if self.is_tiny else canonical_bytes(self._spec)

    @classmethod
    def from_bytes(cls, data: bytes, *, expected_sha256: str | None = None) -> "Codec":
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise CompatibilityError("tokenizer hash mismatch")
        spec = load_json(_Spec, data)
        if spec.codec == "tiny-bytes-v1":
            if spec != cls.tiny()._spec:
                raise CompatibilityError("invalid tiny codec")
            return cls.tiny()
        fit = spec.fit
        if (
            spec.special_ids != SPECIAL
            or spec.byte_offset != OFFSET
            or fit is None
            or fit.library_version != tokenizers.__version__
            or spec.vocab_size > fit.requested_size
            or tuple(sorted(pre_tokenizers.ByteLevel.alphabet())) != fit.alphabet
        ):
            raise CompatibilityError("incompatible BPE codec")
        vocab = {char: i for i, char in enumerate(fit.alphabet)}
        for left, right in fit.merges:
            if left not in vocab or right not in vocab:
                raise CompatibilityError("unknown BPE merge input")
            vocab.setdefault(left + right, len(vocab))
        if len(vocab) + OFFSET != spec.vocab_size:
            raise CompatibilityError("incorrect BPE vocabulary size")
        model = models.BPE(vocab=vocab, merges=list(fit.merges))
        return cls(spec, _new_tokenizer(model))

    def encode(self, text: str) -> tuple[int, ...]:
        values: Iterable[int] = (
            self._tokenizer.encode(text, add_special_tokens=False).ids
            if self._tokenizer
            else text.encode("utf-8")
        )
        return tuple(value + OFFSET for value in values)

    def decode(self, ids: Iterable[int]) -> str:
        values = []
        for token in ids:
            if not OFFSET <= token < self.vocab_size:
                raise ValueError("expected content token in vocabulary")
            values.append(token - OFFSET)
        if self._tokenizer:
            return self._tokenizer.decode(values)
        return bytes(values).decode("utf-8")
