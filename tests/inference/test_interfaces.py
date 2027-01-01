import json
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.bundle import InferenceBundle, ReferenceFixture
from minigpt.contracts.identity import CompatibilityError, canonical_bytes, load_json
from minigpt.contracts.messages import GenerationResult, Message
from minigpt.entrypoints.preflight import load_tiny
from minigpt.inference.bundle import check_bundle
from minigpt.inference.requests import PreparedReply, ReplyResult, TextDelta, check_stream


@pytest.fixture
def run():
    return load_tiny(Path(__file__).resolve().parents[2] / "configs")


@pytest.fixture
def bundle(run, tmp_path):
    store = LocalArtifactStore(tmp_path)

    def write(kind, data, parents=()):
        return store.publish(store.stage(kind, kind, data, parents=parents))

    parent = sha256(b"mock checkpoint").hexdigest()
    return InferenceBundle(
        architecture_id=run.model.architecture_id,
        candidate_id=run.model.candidate_id,
        loader_id="tiny-loader-v1",
        environment_id="cpu-test",
        parent_checkpoint_sha256=parent,
        config=write("model-config", canonical_bytes(run.model)),
        # Metadata fixture only. No tensors are loaded.
        weights=write("weights", b"synthetic placeholder", (parent,)),
        weights_format="safetensors",
        dtype="fp32",
        unique_parameters=118048,
        tokenizer=run.release.tokenizer,
        template=run.release.template,
        runtime=write("runtime", canonical_bytes(run.runtime)),
        reference=ReferenceFixture(
            input_ids=(1, 3, 71, 5, 4),
            next_logits=(0.0,) * 6 + (1.0,) + (0.0,) * 255,
            greedy_id=6,
            atol=1e-5,
            rtol=1e-4,
        ),
    )


def test_bundle_round_trip_and_rejections(run, bundle):
    raw = canonical_bytes(bundle)
    loaded = load_json(InferenceBundle, raw)
    check_bundle(loaded, run.model, run.runtime)
    assert loaded.bundle_id == bundle.bundle_id
    data = json.loads(raw)
    for change in (
        {"optimizer": data["weights"]},
        {"raw_training_data": []},
        {"weights_format": "pickle"},
        {"weights": data["runtime"]},
        {"weights": data["weights"] | {"parents": []}},
    ):
        with pytest.raises(CompatibilityError):
            load_json(InferenceBundle, json.dumps(data | change).encode())
    for change in (
        {"tokenizer": data["tokenizer"] | {"sha256": "0" * 64}},
        {"unique_parameters": 1},
        {"loader_id": "missing"},
        {"reference": data["reference"] | {"next_logits": []}},
    ):
        with pytest.raises(CompatibilityError):
            check_bundle(
                load_json(InferenceBundle, json.dumps(data | change).encode()),
                run.model,
                run.runtime,
            )


def test_reply_stream(run, bundle):
    prepared = PreparedReply(
        request_id="chat-1",
        bundle_id=bundle.bundle_id,
        tokenizer_sha256=bundle.tokenizer.sha256,
        template_sha256=bundle.template.sha256,
        messages=(Message(role="user", text="A"),),
        input_ids=(1, 3, 71, 5, 4),
        position_ids=tuple(range(5)),
        runtime=run.runtime,
    )
    assert load_json(PreparedReply, canonical_bytes(prepared)) == prepared
    a, b = (TextDelta(request_id="chat-1", text=s) for s in ("A", " B"))
    done = ReplyResult(
        request_id="chat-1",
        bundle_id=bundle.bundle_id,
        input_count=5,
        delivered_text="A B",
        generation=GenerationResult(reason="end", generated_ids=(71, 38, 72, 5)),
    )
    assert check_stream(prepared, (a, b, done)) == done
    for events in (
        (a, b),
        (done, b, done),
        (b, a, done),
        (a.model_copy(update={"request_id": "chat-2"}), b, done),
    ):
        with pytest.raises(CompatibilityError):
            check_stream(prepared, events)
    with pytest.raises(ValidationError):
        GenerationResult(reason="end", generated_ids=(71, 2))
