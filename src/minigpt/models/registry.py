"""Separate fresh initialization from strict CPU FP32 safetensors loading."""

import math
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Digest,
    canonical_bytes,
    content_hash,
)

from .config import ModelConfig
from .gpt import GPT


def _layout(config: ModelConfig) -> GPT:
    # Build without allocating or randomly initializing a second set of weights.
    with torch.device("meta"):
        model = GPT(config)
    config.check_weight_shapes({key: tuple(p.shape) for key, p in model.named_parameters()})
    if sum(p.numel() for p in model.parameters()) != config.parameter_count:
        raise CompatibilityError("Parameter count disagrees with model specification")
    return model


def build_model(config: ModelConfig, *, seed: int = 42) -> GPT:
    """Create fresh weights using an isolated CPU generator."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = _layout(config).to_empty(device="cpu").float()
    residual_std = 0.02 / math.sqrt(2 * config.layers)
    for name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            module.reset_parameters()
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02, generator=generator)
        elif isinstance(module, nn.Linear):
            std = residual_std if name.endswith(("attention.out", "ffn.down")) else 0.02
            nn.init.normal_(module.weight, std=std, generator=generator)
            nn.init.zeros_(module.bias)
    return model


class _WeightManifest(Contract):
    config: ModelConfig
    config_sha256: Digest


def _metadata(config: ModelConfig) -> dict[str, str]:
    # Multiple safetensors metadata keys serialize in arbitrary order, breaking
    # byte-for-byte retries against the immutable artifact store.
    manifest = _WeightManifest(config=config, config_sha256=content_hash(config))
    return {"minigpt-fp32-v1": canonical_bytes(manifest).decode("utf-8")}


def _validate(config: ModelConfig, weights: dict[str, Tensor]) -> None:
    config.check_weight_shapes({key: tuple(p.shape) for key, p in weights.items()})
    for key, weight in weights.items():
        if weight.dtype != torch.float32 or not torch.isfinite(weight).all():
            raise CompatibilityError(f"Expected finite FP32 tensor for {key}")


def save_model(model: GPT, path: Path) -> None:
    """Write a single staged artifact. Publication and byte hashes belong to the store."""
    weights = model.state_dict()
    _validate(model.config, weights)
    save_file(weights, path, metadata=_metadata(model.config))


def load_model(path: Path, config: ModelConfig) -> GPT:
    """Require an exact resolved config including tokenizer, template and candidate."""
    try:
        with safe_open(path, framework="pt", device="cpu") as archive:
            if archive.metadata() != _metadata(config):
                raise CompatibilityError(
                    "Weight metadata does not match expected model configuration"
                )
            weights = {name: archive.get_tensor(name) for name in archive.keys()}
    except SafetensorError as exc:
        raise CompatibilityError(f"Invalid safetensors artifact: {exc}") from exc
    _validate(config, weights)
    model = _layout(config)
    model.load_state_dict(weights, strict=True, assign=True)
    return model
