from pathlib import Path

import pytest
import torch

from minigpt.contracts.identity import CompatibilityError, content_hash
from minigpt.contracts.inputs import TokenInputs
from minigpt.models.config import ModelConfig, fixture_config, resolve_model_config
from minigpt.models.registry import build_model

MODELS = Path(__file__).resolve().parents[2] / "configs/models"


@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("a", 32_074_112),
        ("b", 67_551_936),
        ("c", 69_960_128),
        ("d", 95_291_904),
        ("e", 97_067_424),
        ("f", 123_647_488),
    ],
)
def test_candidates_one_at_a_time(name, count):
    config = resolve_model_config(MODELS / "base.json", MODELS / f"{name}.json")
    assert config.candidate_id == name.upper()
    assert config.parameter_count == count
    model = build_model(config)
    assert sum(p.numel() for p in model.parameters()) == count
    config.check_weight_shapes({k: tuple(v.shape) for k, v in model.state_dict().items()})
    # Exercise both context boundaries on the smallest candidate.
    for length in (1, 2, 1023, 1024, 1025) if name == "a" else (2,):
        tokens = TokenInputs(
            input_ids=((1,) + (12287,) * (length - 1),),
            position_ids=(tuple(range(length)),),
            segment_ids=((0,) * length,),
            valid_mask=((True,) * length,),
        )
        if length > config.context_length:
            with pytest.raises(CompatibilityError):
                model(tokens)
            continue
        with torch.no_grad():
            logits = model(tokens)
        assert logits.shape == (1, length, 12288)
        assert torch.isfinite(logits).all()


def test_pilot_is_distinct_and_uses_exact_gelu():
    pilot = resolve_model_config(MODELS / "base.json", MODELS / "b-gelu.json")
    regular = resolve_model_config(MODELS / "base.json", MODELS / "b.json")
    assert content_hash(pilot) != content_hash(regular)
    assert pilot.ffn == "gelu" and pilot.ffn_width == 2560
    model = build_model(pilot)
    assert sum(p.numel() for p in model.parameters()) == pilot.parameter_count
    ffn = model.blocks[0].ffn
    x = torch.linspace(-1, 1, 640)
    z = ffn.up(x)
    expected = ffn.down(z * 0.5 * (1 + torch.erf(z / 2**0.5)))
    torch.testing.assert_close(ffn(x), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ffn": "gelu"},
        {"candidate_id": "C"},
        {"width": 64},
        {"heads": 8},
        {"ffn_width": 2560},
        {"context_length": 32},
        {"tokenizer_sha256": "9" * 64},
        {"unexpected": 1},
        {"tied_embeddings": 1},
        {"tied_embeddings": False},
    ],
)
def test_catalogue_rejects_conflicting_overrides(overrides):
    regular = resolve_model_config(MODELS / "base.json", MODELS / "b.json")
    with pytest.raises(ValueError):
        ModelConfig.model_validate(regular.model_dump() | overrides)


def test_fixture_cannot_use_catalogue():
    with pytest.raises(CompatibilityError):
        resolve_model_config(MODELS / "base.json", MODELS / "tiny.json")


def test_bpe_fixture_is_distinct_from_bytes():
    fixture = fixture_config(vocab_size=280, tokenizer_sha256="1" * 64, template_sha256="2" * 64)
    assert fixture.architecture_id == "fixture-bpe-v1" and fixture.candidate_id == "fixture-a"
    assert fixture.context_length == 128
    assert fixture.weight_shapes()["token_embedding.weight"] == (280, 64)
    assert fixture.parameter_count == 118048 + (128 - 32 + 280 - 262) * 64
    for fields in (
        {"candidate_id": "tiny-a"},
        {"architecture_id": "tiny-bytes-v1"},
        {"tokenizer_sha256": None, "template_sha256": None},
        {"context_length": 32},
        {"vocab_size": 261},
        {"vocab_size": 65537},
    ):
        with pytest.raises(ValueError):
            ModelConfig.model_validate(fixture.model_dump() | fields)
