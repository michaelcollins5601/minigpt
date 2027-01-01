import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from minigpt.contracts.identity import CompatibilityError, canonical_bytes, content_hash
from minigpt.data.codec import Codec
from minigpt.data.fixtures import open_streams, publish
from minigpt.data.packing import microbatches
from minigpt.data.preparation import JsonSource, prepare
from minigpt.data.reader import BatchReader
from minigpt.data.release import load_release
from minigpt.data.sampling import Recipe
from minigpt.data.tasks import freeze_tasks, open_validation_tasks
from minigpt.entrypoints.prepare_fixture import one_pass

DATA = Path(__file__).resolve().parents[2] / "configs/data"


@pytest.fixture
def corpus():
    return prepare(JsonSource(DATA / "synthetic.json"))


@pytest.fixture
def release(tmp_path, corpus):
    root = tmp_path / "pt"
    codec = Codec.fit(corpus)
    publish(root, corpus, codec, one_pass(corpus, codec))
    return root / "release.json"


def test_reproducible_release_and_readback(tmp_path, corpus, release):
    codec = Codec.fit(corpus)
    recipe = one_pass(corpus, codec)
    first = load_release(release)
    assert publish(release.parent, corpus, codec, recipe) == first
    assert publish(tmp_path / "copy", corpus, codec, recipe) == first
    with pytest.raises(FileExistsError):
        publish(release.parent, corpus, codec, recipe.model_copy(update={"seed": 5}))
    assert load_release(release) == first
    streams = open_streams(release)
    assert streams.quick == streams.validation[:1]
    assert len(streams.validation) == 2
    assert sum(b.learned_stop_targets for b in streams.train) == len(corpus.select("pt", "train"))
    assert [b.scored_targets for b in streams.train] == [64, 64, 64, 58]
    # One little-endian token per target, plus one BOS per record.
    payload = (release.parent / "tokens.bin").read_bytes()
    assert payload[:2] == b"\x01\x00"
    assert len(payload) == 2 * (first.train_targets + first.validation_targets + 8)


@pytest.mark.parametrize("phase", ["pt", "sft"])
def test_transactional_replay_in_new_process(tmp_path, corpus, phase):
    codec = Codec.fit(corpus)
    recipe = (
        one_pass(corpus, codec)
        if phase == "pt"
        else Recipe(phase="sft", context_length=128, targets_per_update=8)
    )
    root = tmp_path / phase
    publish(root, corpus, codec, recipe)
    path = root / "release.json"
    streams = open_streams(path)
    reader = BatchReader(streams)
    original = reader.cursor
    first, after = reader.read_batch()
    assert reader.cursor == original and reader.read_batch() == (first, after)
    reader.commit(after)
    with pytest.raises(CompatibilityError):
        reader.commit(after)
    validation = BatchReader(streams, "validation")
    assert validation.read_batch()[0] == streams.quick[0]
    assert reader.cursor == after
    assert BatchReader(streams, restore=after).read_batch() == reader.read_batch()
    expected, next_cursor = reader.read_batch()
    assert content_hash(expected) == after.next_update_fingerprint
    (tmp_path / "cursor.json").write_bytes(canonical_bytes(after))
    code = """
import sys
from pathlib import Path
from minigpt.contracts.identity import canonical_bytes,load_config
from minigpt.data.fixtures import open_streams
from minigpt.data.loading import Cursor
from minigpt.data.reader import BatchReader
reader=BatchReader(open_streams(Path(sys.argv[1])),restore=load_config(Cursor,Path("cursor.json")))
assert not {"torch","minigpt.engine","minigpt.models","azure"} & sys.modules.keys()
for item in reader.read_batch():
    print(canonical_bytes(item).decode())
"""
    result = subprocess.check_output([sys.executable, "-I", "-c", code, path], cwd=tmp_path)
    assert result.splitlines() == [canonical_bytes(expected), canonical_bytes(next_cursor)]
    while reader.cursor.next_update_fingerprint is not None:
        batch, proposed = reader.read_batch()
        assert sum(b.scored_targets for b in microbatches(batch, 1)) == batch.scored_targets
        reader.commit(proposed)
    assert reader.cursor.total_scored_targets == streams.release.train_targets
    if phase == "sft":
        assert reader.cursor.learned_stop_targets == 4
        assert reader.cursor.assistant_content_targets == 21
    with pytest.raises(StopIteration):
        BatchReader(streams, restore=reader.cursor).read_batch()


@pytest.mark.parametrize(
    "field",
    [
        "release_id",
        "next_update_fingerprint",
        "stream_plan_id",
        "total_scored_targets",
        "next_update_index",
    ],
)
def test_tampered_cursor_rejected(release, field):
    streams = open_streams(release)
    cursor = BatchReader(streams).cursor
    change = "0" * 64 if isinstance(getattr(cursor, field), str) else 1
    with pytest.raises(CompatibilityError):
        BatchReader(streams, restore=cursor.model_copy(update={field: change}))
    with pytest.raises(CompatibilityError):
        BatchReader(streams, "validation", restore=cursor)


@pytest.mark.parametrize(
    "asset", ["tokens.bin", "stream_plan.json", "tokenizer.json", "splits.json", "template.json"]
)
def test_corrupt_assets_rejected(release, asset):
    file = release.parent / asset
    raw = file.read_bytes()
    file.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(CompatibilityError):
        load_release(release)


def test_rehashed_inconsistent_plan_rejected(release):
    path = release.parent / "stream_plan.json"
    plan = json.loads(path.read_bytes())
    plan["train"][1] = plan["train"][0]
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    manifest = json.loads(release.read_bytes())
    manifest["stream_plan"].update(sha256=sha256(raw).hexdigest(), size_bytes=len(raw))
    release.write_text(json.dumps(manifest))
    with pytest.raises(CompatibilityError, match="stream plan"):
        open_streams(release)


def test_separate_chat_evaluation(tmp_path, corpus, release):
    validation = freeze_tasks(tmp_path / "validation", corpus)
    private = freeze_tasks(tmp_path / "private", corpus, heldout=True)
    tasks = open_validation_tasks(validation)
    assert len(tasks) == 2 and all(t.history[-1].role == "user" for t in tasks)
    assert {t.group_id for t in tasks} == {r.group_id for r in corpus.select("sft", "validation")}
    with pytest.raises(CompatibilityError):
        open_validation_tasks(private)
    with pytest.raises(CompatibilityError):
        open_streams(private)
    with pytest.raises(ValueError):
        BatchReader(open_streams(release), "heldout")
    hidden = corpus.select("sft", "heldout")[0]
    for path in release.parent.iterdir():
        assert hidden.record_id.encode() not in path.read_bytes()
    validation.write_text(validation.read_text().replace("Red.", "Blue."))
    with pytest.raises(CompatibilityError):
        open_validation_tasks(validation)


def test_publish_rejects_different_training_sample(tmp_path, corpus):
    codec = Codec.fit(corpus)
    subset = corpus.model_copy(update={"records": corpus.records[2:]})
    with pytest.raises(CompatibilityError, match="training sample"):
        publish(tmp_path / "partial", subset, codec, one_pass(subset, codec))
    assert not (tmp_path / "partial").exists()
