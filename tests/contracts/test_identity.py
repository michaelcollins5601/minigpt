import json
from hashlib import sha256

import pytest
from pydantic import ValidationError

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import CompatibilityError, canonical_bytes, content_hash, load_json
from minigpt.contracts.messages import Message


def test_versioned_canonical_wire_bytes():
    msg = Message(role="user", text="שלום")
    raw = '{"role":"user","schema_version":1,"text":"שלום"}'.encode()
    assert canonical_bytes(msg) == raw
    assert content_hash(msg) == sha256(raw).hexdigest()
    assert load_json(Message, raw) == msg
    with pytest.raises(ValidationError):
        msg.text = "edited"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"role": "user", "text": "hi"},
        {"schema_version": 1, "text": "hi"},
        {"schema_version": 1, "role": "system", "text": "hi"},
        {"schema_version": 1, "role": "user", "text": 5},
        {"schema_version": 1, "role": "user", "text": "hi", "unknown": True},
        *({"role": "user", "text": "hi", "schema_version": v} for v in (2, 1.0, True, "1")),
    ],
)
def test_strict_schema(bad):
    with pytest.raises(CompatibilityError):
        load_json(Message, json.dumps(bad).encode())


def test_reject_duplicate_key():
    with pytest.raises(CompatibilityError, match="Duplicate"):
        load_json(Message, b'{"schema_version":1,"role":"user","text":"x","text":"y"}')


def ref(uri):
    return ArtifactRef(
        artifact_id="id", kind="template", sha256=sha256(b"x").hexdigest(), size_bytes=1, uri=uri
    )


@pytest.mark.parametrize(
    "uri",
    [
        "../x",
        "a/../x",
        "a/./x",
        "a//x",
        "/x",
        "a\\x",
        "C:/x",
        "file:///a/../x",
        "a/%2e%2e/x",
        "az://data/../x",
        "https://user:secret@example.org/file",
        "https://example.org/file?key=x",
    ],
)
def test_invalid_location(uri):
    with pytest.raises(ValidationError):
        ref(uri)


def test_relative_verification_rejects_escape(tmp_path):
    root = tmp_path / "config"
    root.mkdir()
    (tmp_path / "outside").write_bytes(b"x")
    (root / "link").symlink_to(tmp_path / "outside")
    for uri in ("link", "missing", "file:///outside"):
        with pytest.raises(CompatibilityError):
            ref(uri).verify_local(root)
