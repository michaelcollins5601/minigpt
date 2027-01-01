"""Versioned CPU fixtures and the mg02-v12k catalogue. No torch import required."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import PositiveInt, model_validator

from minigpt.contracts.identity import CompatibilityError, Contract, Digest, load_config


class ModelBase(Contract):
    architecture_id: Literal["tiny-bytes-v1", "fixture-bpe-v1", "mg02-v12k"]
    vocab_size: PositiveInt
    context_length: PositiveInt
    # Catalogue shape checks precede preparation of the production codec.
    tokenizer_sha256: Digest | None
    template_sha256: Digest | None
    positions: Literal["learned-absolute"]
    norm: Literal["pre-layernorm"]
    ffn: Literal["swiglu", "gelu"]
    tied_embeddings: bool

    @model_validator(mode="after")
    def check_language(self) -> Self:
        if not self.tied_embeddings:
            raise ValueError("Tied token and output embeddings are required")
        if self.architecture_id == "fixture-bpe-v1":
            if self.context_length != 128 or not 262 <= self.vocab_size <= 65536:
                raise ValueError("BPE fixtures require context 128 and a uint16 vocabulary")
        elif (self.vocab_size, self.context_length) != (
            (262, 32) if self.architecture_id == "tiny-bytes-v1" else (12288, 1024)
        ):
            raise ValueError("Vocabulary or context incompatible with architecture")
        if (self.tokenizer_sha256 is None) != (self.template_sha256 is None):
            raise ValueError("Bind both tokenizer and template together")
        if self.architecture_id != "mg02-v12k" and self.tokenizer_sha256 is None:
            raise ValueError("Synthetic model requires tokenizer and template hashes")
        return self


# Candidate names identify fixed experiment dimensions, including for a loaded config.
_DIMENSIONS = {
    "tiny-a": (2, 64),
    "fixture-a": (2, 64),
    "A": (8, 512),
    "B": (12, 640),
    "C": (20, 512),
    "D": (12, 768),
    "E": (18, 640),
    "F": (16, 768),
    "B-GELU": (12, 640),
}


class Candidate(Contract):
    candidate_id: str
    layers: PositiveInt
    width: PositiveInt
    heads: PositiveInt
    ffn_width: PositiveInt

    @model_validator(mode="after")
    def check_dimensions(self) -> Self:
        if _DIMENSIONS.get(self.candidate_id) != (self.layers, self.width):
            raise ValueError("Unknown candidate or conflicting layer count or width")
        m = 4 * self.width if self.candidate_id == "B-GELU" else 8 * round(self.width / 3)
        if self.width != 64 * self.heads or self.ffn_width != m:
            raise ValueError(f"Expected 64-wide heads and FFN width {m}")
        return self


class ModelConfig(ModelBase, Candidate):
    """Resolved configuration with a single copy of each tied tensor."""

    @model_validator(mode="after")
    def check_variant(self) -> Self:
        expected = {"tiny-a": "tiny-bytes-v1", "fixture-a": "fixture-bpe-v1"}.get(
            self.candidate_id, "mg02-v12k"
        )
        if self.architecture_id != expected:
            raise ValueError("Candidate incompatible with architecture")
        if (self.ffn == "gelu") != (self.candidate_id == "B-GELU"):
            raise ValueError("Only the B-GELU pilot uses GELU")
        return self

    @property
    def parameter_count(self) -> int:
        """Analytical count, independent of tensor construction and shape inspection."""
        d, m = self.width, self.ffn_width
        shared = (self.vocab_size + self.context_length + 2) * d
        branches = 2 if self.ffn == "swiglu" else 1
        feed_forward = branches * (d + 1) * m + d * (m + 1)
        return shared + self.layers * (4 * d * d + 8 * d + feed_forward)

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        d, m = self.width, self.ffn_width
        shapes: dict[str, tuple[int, ...]] = {
            "token_embedding.weight": (self.vocab_size, d),
            "position_embedding.weight": (self.context_length, d),
            "final_norm.weight": (d,),
            "final_norm.bias": (d,),
        }
        for layer in range(self.layers):
            for name, shape in {
                "norm1": (d,),
                "attention.qkv": (3 * d, d),
                "attention.out": (d, d),
                "norm2": (d,),
                **({"ffn.gate": (m, d)} if self.ffn == "swiglu" else {}),
                "ffn.up": (m, d),
                "ffn.down": (d, m),
            }.items():
                key = f"blocks.{layer}.{name}"
                shapes[key + ".weight"] = shape
                shapes[key + ".bias"] = (shape[0],)
        return shapes

    def check_weight_shapes(self, actual: Mapping[str, tuple[int, ...]]) -> None:
        expected = self.weight_shapes()
        if expected.keys() != actual.keys():
            raise CompatibilityError(
                f"Unexpected or missing weight keys: {sorted(expected.keys() ^ actual.keys())}"
            )
        for key, shape in expected.items():
            if actual[key] != shape:
                raise CompatibilityError(f"Wrong shape for {key}, expected {shape}")


def resolve_model_config(base: Path, candidate: Path) -> ModelConfig:
    common = load_config(ModelBase, base)
    variant = load_config(Candidate, candidate)
    if common.ffn != "swiglu":
        raise CompatibilityError("The common base requires SwiGLU")
    fields = common.model_dump() | variant.model_dump()
    if variant.candidate_id == "B-GELU":
        fields["ffn"] = "gelu"
    try:
        return ModelConfig.model_validate(fields)
    except ValueError as exc:
        raise CompatibilityError(f"Incompatible model configuration: {exc}") from exc


def fixture_config(*, vocab_size: int, tokenizer_sha256: str, template_sha256: str) -> ModelConfig:
    """Bind the small CPU decoder to a particular fitted synthetic BPE release."""
    return ModelConfig(
        architecture_id="fixture-bpe-v1",
        candidate_id="fixture-a",
        layers=2,
        width=64,
        heads=1,
        ffn_width=168,
        vocab_size=vocab_size,
        context_length=128,
        tokenizer_sha256=tokenizer_sha256,
        template_sha256=template_sha256,
        positions="learned-absolute",
        norm="pre-layernorm",
        ffn="swiglu",
        tied_embeddings=True,
    )
