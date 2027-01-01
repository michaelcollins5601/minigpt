import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from minigpt.contracts.identity import CompatibilityError, canonical_bytes, content_hash, load_json
from minigpt.data.loading import Batch, Cursor, Source
from minigpt.data.release import DataRelease, load_release

FIXTURE = Path(__file__).resolve().parents[2] / "configs" / "data"


def test_verified_release_and_fixture_counts():
    release = load_release(FIXTURE / "tiny.json")
    assert load_json(DataRelease, canonical_bytes(release)) == release
    split = json.loads((FIXTURE / release.splits.uri).read_bytes())
    plan = json.loads((FIXTURE / release.stream_plan.uri).read_bytes())
    train = [record for update in plan["train_updates"] for record in update]
    assert set(train).isdisjoint(plan["validation"])
    for name, ids, count in (
        ("train", train, release.train_targets),
        ("validation", plan["validation"], release.validation_targets),
    ):
        # Tiny codec has one token per byte. Each complete document also predicts EOS.
        lengths = [len(split[name][record].encode()) + 1 for record in ids]
        assert set(lengths) == {plan["targets_per_document"]}
        assert sum(lengths) == count


@pytest.mark.parametrize(
    "filename", ["tokenizer.json", "splits.json", "template.json", "stream_plan.json"]
)
def test_same_size_corrupt_asset_rejected(tmp_path, filename):
    root = shutil.copytree(FIXTURE, tmp_path / "release")
    asset = root / filename
    asset.write_bytes(asset.read_bytes().replace(b"1", b"2", 1))
    with pytest.raises(CompatibilityError):
        load_release(root / "tiny.json")


def source(name):
    return Source(
        source_id="tiny-synthetic", record_id=name, group_id=name, occurrence_id=f"{name}-1"
    )


def test_logical_update_round_trip_and_verified_cursors():
    release = load_release(FIXTURE / "tiny.json")
    content = tuple(byte + 6 for byte in b"A blue boat floated on the sea.")
    batch = Batch(
        logical_update_id="validation-0",
        phase="pt",
        input_ids=((1, *content),),
        targets=((*content, 2),),
        position_ids=(tuple(range(32)),),
        segment_ids=((0,) * 32,),
        valid_mask=((True,) * 32,),
        target_kind=(("pt_content",) * 31 + ("pt_eos",),),
        sources=((source("boat"),),),
    )
    before = Cursor(
        release_id=release.release_id,
        stream_plan_id=release.stream_plan.sha256,
        split="validation",
        phase="pt",
        next_update_index=0,
        next_update_fingerprint=content_hash(batch),
        total_scored_targets=0,
        assistant_content_targets=0,
        learned_stop_targets=0,
    )
    after = Cursor(
        **{
            **before.model_dump(),
            "next_update_index": 1,
            "next_update_fingerprint": None,
            "total_scored_targets": 32,
            "learned_stop_targets": 1,
        }
    )
    restored = load_json(Cursor, canonical_bytes(before))
    load_json(Batch, canonical_bytes(batch)).check_progress(release, restored, after)
    with pytest.raises(CompatibilityError, match="fingerprint"):
        batch.model_copy(update={"logical_update_id": "other"}).check_progress(
            release, before, after
        )
    with pytest.raises(CompatibilityError, match="progress"):
        batch.check_progress(release, before, before)
    with pytest.raises(CompatibilityError, match="stream"):
        batch.check_progress(release, before, after.model_copy(update={"split": "train"}))
    with pytest.raises(CompatibilityError, match="end marker"):
        batch.check_progress(
            release,
            before,
            after.model_copy(update={"next_update_fingerprint": content_hash(batch)}),
        )


def test_packed_inputs_and_masked_labels():
    batch = Batch(
        logical_update_id="packed-0",
        phase="pt",
        input_ids=((1, 20, 21, 1, 30, 0),),
        targets=((20, 21, 2, 30, 2, -100),),
        position_ids=((0, 1, 2, 0, 1, 0),),
        segment_ids=((0, 0, 0, 1, 1, -1),),
        valid_mask=((True, True, True, True, True, False),),
        target_kind=(("pt_content", "pt_content", "pt_eos", "pt_content", "pt_eos", "ignored"),),
        sources=((source("first"), source("second")),),
    )
    assert (batch.scored_targets, batch.learned_stop_targets) == (5, 2)
    assert batch.valid_input_tokens == 5
    assert batch.scored_targets_by_source == {"tiny-synthetic": 5}
    for invalid in (
        {"position_ids": ((0, 1, 2, 3, 4, 0),)},
        {"segment_ids": ((0, 0, 0, 1, 0, -1),)},
        {"valid_mask": ((True,) * 5,)},
        {"sources": ((source("first"),),)},
        {"targets": ((21, 21, 2, 30, 2, -100),)},
        {"targets": ((20, 21, 1, 30, 2, -100),)},
        {"targets": ((20, 21, 2, 30, 2, 0),)},
    ):
        with pytest.raises(ValidationError):
            Batch.model_validate({**batch.model_dump(), **invalid})


def test_sft_context_is_visible_but_ignored_by_loss():
    batch = Batch(
        logical_update_id="sft-0",
        phase="sft",
        input_ids=((1, 3, 20, 5, 4, 21),),
        targets=((-100, -100, -100, -100, 21, 5),),
        position_ids=(tuple(range(6)),),
        segment_ids=((0,) * 6,),
        valid_mask=((True,) * 6,),
        target_kind=(("ignored",) * 4 + ("assistant_content", "assistant_end"),),
        sources=((source("dialogue"),),),
    )
    assert batch.valid_input_tokens == 6
    assert (batch.scored_targets, batch.assistant_content_targets, batch.learned_stop_targets) == (
        2,
        1,
        1,
    )
