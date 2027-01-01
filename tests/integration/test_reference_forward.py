"""Exercise model + data through the shared schema without a training engine."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from minigpt.contracts.messages import Message
from minigpt.data.codec import Codec
from minigpt.data.encoding import encode_dialogue, encode_document
from minigpt.data.fixtures import open_streams
from minigpt.data.packing import microbatches, pack
from minigpt.data.reader import BatchReader
from minigpt.data.sampling import Span
from minigpt.entrypoints.preflight import load_tiny
from minigpt.models.registry import build_model

ROOT = Path(__file__).resolve().parents[2] / "configs"


def test_original_release_forward_and_backward():
    run = load_tiny(ROOT)
    streams = open_streams(ROOT / "data/tiny.json")
    assert streams.release == run.release
    reader = BatchReader(streams)
    model = build_model(run.model)
    batch, after = reader.read_batch()
    logits = model(batch)
    assert logits.shape == (1, 32, 262)
    loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(batch.targets))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert after.total_scored_targets == 32
    assert reader.cursor.total_scored_targets == 0


@pytest.mark.parametrize("phase", ["pt", "sft"])
@torch.no_grad()
def test_packing_preserves_every_valid_logit(phase):
    model = build_model(load_tiny(ROOT).model).eval()
    codec = Codec.tiny()

    def example(name):
        ids = dict(record_id=name, group_id=name, source_id="demo")
        if phase == "pt":
            return encode_document(name, codec, **ids)
        return encode_dialogue(
            (Message(role="user", text=name), Message(role="assistant", text="a")), codec, **ids
        )

    records = tuple(example(name) for name in ("first", "second", "third"))
    spans = tuple(
        Span(index=i, pass_number=1, start=0, length=len(r.input_ids))
        for i, r in enumerate(records)
    )
    width = spans[0].length + spans[1].length
    batch = pack(records, spans, width, "combined")
    assert batch.shape == (2, width)
    assert not batch.valid_mask[1][-1]
    actual = model(batch)
    assert actual.isfinite().all()
    for i, span in enumerate(spans):
        standalone = pack(records, (span,), width, "single")
        start = spans[0].length if i == 1 else 0
        torch.testing.assert_close(
            actual[i // 2, start : start + span.length], model(standalone)[0]
        )
    torch.testing.assert_close(torch.cat([model(b) for b in microbatches(batch, 1)]), actual)


def test_offline_bpe_both_phases_through_same_decoder(tmp_path):
    import subprocess
    import sys

    from minigpt.contracts.identity import CompatibilityError
    from minigpt.data.encoding import encode_prompt
    from minigpt.data.tasks import open_validation_tasks
    from minigpt.entrypoints.preflight import check_model_data
    from minigpt.models.config import fixture_config
    from minigpt.models.generation import generate_tokens
    from minigpt.models.registry import load_model, save_model

    command = [
        sys.executable,
        "-I",
        "-m",
        "minigpt.entrypoints.prepare_fixture",
        tmp_path,
        "--source",
        ROOT / "data/synthetic.json",
    ]
    assert subprocess.check_output(command, cwd=tmp_path) == subprocess.check_output(
        command, cwd=tmp_path
    )
    pt = open_streams(tmp_path / "pt/release.json")
    sft = open_streams(tmp_path / "sft/release.json")
    config = fixture_config(
        vocab_size=pt.release.vocab_size,
        tokenizer_sha256=pt.release.tokenizer.sha256,
        template_sha256=pt.release.template.sha256,
    )
    with pytest.raises(CompatibilityError, match="tokenizer"):
        check_model_data(config.model_copy(update={"tokenizer_sha256": "0" * 64}), pt.release)
    model = build_model(config)
    for stream in (pt, sft):
        check_model_data(config, stream.release)
        for batch in stream.train + stream.validation:
            model.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(batch.targets))
            loss.backward()
            assert loss.isfinite() and all(p.grad.isfinite().all() for p in model.parameters())
    save_model(model, tmp_path / "fixture.safetensors")
    restored = load_model(tmp_path / "fixture.safetensors", config)
    tasks = open_validation_tasks(next((tmp_path / "validation").glob("*.json")))
    codec = Codec.from_bytes(
        (tmp_path / "pt/tokenizer.json").read_bytes(), expected_sha256=config.tokenizer_sha256
    )
    for task in tasks:
        prompt = encode_prompt(task.history, codec)
        result = generate_tokens(model, prompt, max_new_tokens=4)
        assert result.reason in {"length", "end", "eos"}
        assert generate_tokens(restored, prompt, max_new_tokens=4) == result
