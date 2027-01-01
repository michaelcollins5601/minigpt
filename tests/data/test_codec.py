import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from minigpt.contracts.identity import CompatibilityError
from minigpt.data.codec import Codec
from minigpt.data.preparation import JsonSource, prepare

DATA = Path(__file__).parents[2] / "configs/data"


def test_legacy_bytes():
    codec = Codec.from_bytes((DATA / "tokenizer.json").read_bytes())
    assert codec.encode("cat") == (105, 103, 122)
    assert codec.vocab_size == 262 and codec.is_tiny
    assert codec.to_bytes() == (DATA / "tokenizer.json").read_bytes()


def test_pt_only_fit_and_stable_persistence():
    corpus = prepare(JsonSource(DATA / "synthetic.json"))
    codec = Codec.fit(corpus)
    assert codec.vocab_size == 280
    sample = corpus.select("pt", "train")
    other = corpus.model_copy(update={"records": tuple(reversed(sample))})
    assert Codec.fit(other).to_bytes() == codec.to_bytes()
    assert len(codec.encode("The little train")) < len(b"The little train")
    for kind in (Codec.tiny(), codec):
        payload = kind.to_bytes()
        restored = Codec.from_bytes(payload, expected_sha256=sha256(payload).hexdigest())
        for text in (" <assistant> <eos> <pad> <end> <user> <bos>", "a\n\nb!", "🤓 café שלום", ""):
            ids = restored.encode(text)
            assert all(6 <= i < kind.vocab_size for i in ids)
            assert ids == kind.encode(text)
            assert restored.decode(ids) == text
        for i in [5, kind.vocab_size]:
            with pytest.raises(ValueError):
                restored.decode((i,))
    with pytest.raises(ValueError, match="no PT"):
        Codec.fit(corpus.model_copy(update={"records": corpus.select("sft", "train")}))


def test_hash_and_recipe_mismatch():
    codec = Codec.fit(prepare(JsonSource(DATA / "synthetic.json")))
    payload = codec.to_bytes()
    with pytest.raises(CompatibilityError, match="hash"):
        Codec.from_bytes(payload, expected_sha256="0" * 64)
    for key, value in [
        ("vocab_size", 279),
        ("byte_offset", 7),
        ("special_ids", {"pad": 1}),
        ("library_version", "0"),
        ("merges", [["missing", "missing"]]),
    ]:
        data = json.loads(payload)
        target = data if key in data else data["fit"]
        target[key] = value
        with pytest.raises(CompatibilityError):
            Codec.from_bytes(json.dumps(data).encode())


def test_fresh_process_bytes_and_legacy_distinction(tmp_path):
    corpus = prepare(JsonSource(DATA / "synthetic.json"))
    byte_bpe = Codec.fit(corpus, vocab_size=262)
    assert not byte_bpe.is_tiny
    assert byte_bpe.encode("A") != Codec.tiny().encode("A")
    script = """
import sys
from pathlib import Path
from minigpt.data.codec import Codec
from minigpt.data.preparation import JsonSource, prepare
codec = Codec.fit(prepare(JsonSource(Path(sys.argv[1]))))
assert not {"torch", "minigpt.engine", "web", "azure"} & sys.modules.keys()
sys.stdout.buffer.write(codec.to_bytes())
"""
    expected = Codec.fit(corpus).to_bytes()
    assert (
        subprocess.check_output(
            [sys.executable, "-I", "-c", script, DATA / "synthetic.json"], cwd=tmp_path
        )
        == expected
    )
    restored = Codec.from_bytes(expected)
    for row in corpus.select("pt", "train"):
        assert restored.decode(restored.encode(row.text)) == row.text
