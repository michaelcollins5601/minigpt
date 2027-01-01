import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from minigpt.contracts.identity import CompatibilityError, content_hash
from minigpt.contracts.inputs import TokenInputs
from minigpt.models.config import resolve_model_config
from minigpt.models.registry import load_model, save_model


def test_round_trip_restores_identity_and_logits(tiny, tmp_path):
    path = tmp_path / "tiny.safetensors"
    inputs = TokenInputs(
        input_ids=((1, 25),),
        position_ids=((0, 1),),
        segment_ids=((0, 0),),
        valid_mask=((True, True),),
    )
    save_model(tiny, path)
    with safe_open(path, framework="pt") as f:
        assert "lm_head.weight" not in f.keys()
        metadata = json.loads(f.metadata()["minigpt-fp32-v1"])
        assert metadata["config_sha256"] == content_hash(tiny.config)
        assert metadata["config"] == tiny.config.model_dump()
    rng = torch.get_rng_state()
    loaded = load_model(path, tiny.config)
    assert torch.equal(rng, torch.get_rng_state())
    assert loaded.output_weight is loaded.token_embedding.weight
    assert torch.equal(tiny(inputs), loaded(inputs))
    loaded(inputs).sum().backward()
    assert all(p.grad is not None for p in loaded.parameters())


def test_identical_weights_produce_identical_artifacts(tiny, tmp_path):
    path = tmp_path / "weights.safetensors"
    save_model(tiny, path)
    original = path.read_bytes()
    for _ in range(5):
        save_model(tiny, path)
        assert path.read_bytes() == original


@pytest.mark.parametrize("field", ["tokenizer_sha256", "template_sha256"])
def test_same_shape_different_contract(tiny, tmp_path, field):
    path = tmp_path / "tiny.safetensors"
    save_model(tiny, path)
    with pytest.raises(CompatibilityError, match="metadata"):
        load_model(path, tiny.config.model_copy(update={field: "f" * 64}))


def test_pilot_and_family_disagree(tiny, tmp_path):
    models = Path(__file__).resolve().parents[2] / "configs/models"
    config = resolve_model_config(models / "base.json", models / "b-gelu.json")
    path = tmp_path / "tiny.safetensors"
    save_model(tiny, path)
    with pytest.raises(CompatibilityError, match="metadata"):
        load_model(path, config)


@pytest.mark.parametrize(
    "error", ["extra", "missing", "shape", "dtype", "nonfinite", "format", "truncated"]
)
def test_strict_weight_validation(tiny, tmp_path, error):
    path = tmp_path / "original.safetensors"
    save_model(tiny, path)
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata()
    weights = tiny.state_dict()
    key = "final_norm.weight"
    if error == "extra":
        weights["lm_head.weight"] = weights["token_embedding.weight"].clone()
    elif error == "missing":
        del weights[key]
    elif error == "shape":
        weights[key] = weights[key][:3]
    elif error == "dtype":
        weights[key] = weights[key].half()
    elif error == "nonfinite":
        weights[key][0] = torch.inf
    elif error == "format":
        metadata["format"] = "unknown"
    bad_path = tmp_path / "invalid.safetensors"
    save_file(weights, bad_path, metadata=metadata)
    if error == "truncated":
        bad_path.write_bytes(bad_path.read_bytes()[:128])
    with pytest.raises(CompatibilityError):
        load_model(bad_path, tiny.config)
