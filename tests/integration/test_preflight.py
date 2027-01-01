import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.identity import CompatibilityError, canonical_bytes, content_hash, load_json
from minigpt.entrypoints.preflight import TinyRun, load_tiny

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def test_read_in_fresh_interpreter(tmp_path):
    run = load_tiny(CONFIGS)
    store = LocalArtifactStore(tmp_path)
    ref = store.publish(store.stage("tiny", "run-config", canonical_bytes(run)))
    script = """
from pathlib import Path
from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.identity import load_json, content_hash
from minigpt.entrypoints.preflight import TinyRun
store = LocalArtifactStore(Path.cwd())
print(content_hash(load_json(TinyRun, store.read(store.resolve('tiny')))))
"""
    assert subprocess.check_output(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, text=True
    ).strip() == content_hash(run)
    assert load_json(TinyRun, store.read(ref)) == run


def test_location_independent_identity_and_version():
    original = load_tiny(CONFIGS)
    record = json.loads(canonical_bytes(original))
    tokenizer = record["release"]["tokenizer"]
    tokenizer["uri"] = "az://container/tokenizer.json"
    moved = load_json(TinyRun, json.dumps(record).encode())
    assert moved != original
    assert moved.release.release_id == original.release.release_id
    assert content_hash(moved) == content_hash(original)
    del tokenizer["schema_version"]
    with pytest.raises(CompatibilityError, match="schema_version"):
        load_json(TinyRun, json.dumps(record).encode())


def test_reject_other_validly_hashed_same_size_tokenizer(tmp_path):
    root = shutil.copytree(CONFIGS, tmp_path / "configs")
    codec = root / "data/tokenizer.json"
    manifest = root / "data/tiny.json"
    data = json.loads(manifest.read_text())
    altered = codec.read_bytes().replace(b"tiny-bytes-v1", b"tiny-bytes-v2")
    assert len(altered) == data["tokenizer"]["size_bytes"]
    codec.write_bytes(altered)
    data["tokenizer"]["sha256"] = sha256(altered).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(CompatibilityError, match="tokenizer"):
        load_tiny(root)


@pytest.mark.parametrize(
    ("file", "overrides"),
    [
        ("models/tiny.json", {"candidate_id": "F"}),
        ("models/tiny.json", {"vocab_size": 12288}),
        ("models/tiny.json", {"heads": 2}),
        ("models/tiny-base.json", {"architecture_id": "mg02-v12k"}),
        ("engine/training/tiny.json", {"targets_per_update": 16}),
        ("data/tiny.json", {"train_targets": 96}),
        ("engine/evaluation/tiny.json", {"max_targets": 33}),
        ("inference/tiny.json", {"context_length": 64}),
        ("inference/tiny.json", {"max_new_tokens": 32}),
    ],
)
def test_incompatible_configs(tmp_path, file, overrides):
    root = shutil.copytree(CONFIGS, tmp_path / "configs")
    config = root / file
    config.write_text(json.dumps(json.loads(config.read_text()) | overrides))
    with pytest.raises(CompatibilityError):
        load_tiny(root)
