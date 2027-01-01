from math import prod
from pathlib import Path

import pytest

from minigpt.contracts.identity import CompatibilityError, canonical_bytes, load_json
from minigpt.data.loading import Batch, Source
from minigpt.entrypoints.preflight import load_tiny
from minigpt.models.io import ModelInput, ModelOutput


def test_tiny_weight_layout_and_batch_conversion():
    model = load_tiny(Path(__file__).resolve().parents[2] / "configs").model
    shapes = model.weight_shapes()
    assert len(shapes) == 32
    assert shapes["blocks.1.attention.qkv.weight"] == (192, 64)
    assert shapes["token_embedding.weight"] == (262, 64)
    assert "lm_head.weight" not in shapes
    assert sum(prod(s) for s in shapes.values()) == 118048
    model.check_weight_shapes(shapes)
    with pytest.raises(CompatibilityError, match="shape"):
        model.check_weight_shapes(shapes | {"final_norm.weight": (1,)})
    with pytest.raises(CompatibilityError, match="keys"):
        model.check_weight_shapes(shapes | {"lm_head.weight": (262, 64)})
    del shapes["token_embedding.weight"]
    with pytest.raises(CompatibilityError, match="keys"):
        model.check_weight_shapes(shapes)
    source = Source(record_id="x", source_id="tiny", group_id="x", occurrence_id="x-0")
    batch = Batch(
        input_ids=((1, 42),),
        position_ids=((0, 1),),
        valid_mask=((True, True),),
        segment_ids=((0, 0),),
        targets=((42, 2),),
        phase="pt",
        logical_update_id="one",
        target_kind=(("pt_content", "pt_eos"),),
        sources=((source,),),
    )
    inputs = ModelInput.from_tokens(batch, model)
    assert load_json(ModelInput, canonical_bytes(inputs)).input_ids == batch.input_ids
    assert not hasattr(inputs, "targets")
    logits = ((0.0,) * 262,) * 2
    ModelOutput(logits=(logits,)).check_shape(inputs, model)
    with pytest.raises(CompatibilityError):
        ModelOutput(logits=(logits[:1],)).check_shape(inputs, model)
