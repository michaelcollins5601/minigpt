"""Local immutable artifact lifecycle, including failures across the publication boundary."""

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.identity import canonical_bytes
from minigpt.contracts.storage import (
    ArtifactConflictError,
    ArtifactIntegrityError,
    ArtifactStore,
)


def test_file_and_bytes_round_trip_across_processes(tmp_path: Path) -> None:
    root = tmp_path / "ריצה 1"
    source = tmp_path / "source"
    content = b"tiny" * 300_000
    source.write_bytes(content)
    store: ArtifactStore = LocalArtifactStore(root)
    staged = store.stage("tiny-1", "weights", source)
    source.unlink()
    assert not (root / "tiny-1").exists()
    with pytest.raises(FileNotFoundError):
        store.read(staged.ref)
    ref = store.publish(staged)
    assert ref.sha256 == hashlib.sha256(content).hexdigest()
    assert ref.size_bytes == len(content)
    assert ref.uri == (root / "tiny-1" / "payload").resolve().as_uri()
    assert store.read(ref) == content
    store.verify(ref)
    assert store.publish(staged) == store.publish(store.stage("tiny-1", "weights", content))
    assert list(root.iterdir()) == [root / "tiny-1"]

    script = """
import sys
from pathlib import Path
from minigpt.adapters.filesystem import LocalArtifactStore
from minigpt.contracts.identity import canonical_bytes
store = LocalArtifactStore(Path(sys.argv[1]))
ref = store.resolve("tiny-1")
assert store.read(ref) == b"tiny" * 300_000
sys.stdout.buffer.write(canonical_bytes(ref))
"""
    assert subprocess.check_output([sys.executable, "-c", script, str(root)]) == canonical_bytes(
        ref
    )


def test_simultaneous_writers_cannot_replace_a_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalArtifactStore(tmp_path)
    items = [store.stage("one", "report", value) for value in (b"a", b"b")]
    rename = os.rename
    ready = Barrier(2, timeout=10)

    def race(src: Path, dst: Path) -> None:
        ready.wait()
        rename(src, dst)

    monkeypatch.setattr(os, "rename", race)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(store.publish, item) for item in items]
    winner = store.resolve("one")
    assert sum(isinstance(r.exception(), ArtifactConflictError) for r in results) == 1
    assert [r.result() for r in results if not r.exception()] == [winner]
    with pytest.raises(ArtifactConflictError):
        store.publish(store.stage("one", "report", store.read(winner), parents=("a" * 64,)))
    assert store.resolve("one") == winner


@pytest.mark.parametrize("name", ["payload", "manifest.json", "COMPLETE"])
@pytest.mark.parametrize("damage", ["missing", "corrupt", "symlink"])
def test_damaged_commit_is_unreadable(tmp_path: Path, name: str, damage: str) -> None:
    store = LocalArtifactStore(tmp_path)
    ref = store.publish(store.stage("one", "report", b"a"))
    path = tmp_path / "one" / name
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"z" * path.stat().st_size)
    else:
        target = path.rename(tmp_path / "outside")
        path.symlink_to(target)
    with pytest.raises(ArtifactIntegrityError):
        store.read(ref)
    with pytest.raises(ArtifactIntegrityError):
        store.resolve("one")
    with pytest.raises(ArtifactIntegrityError):
        store.publish(store.stage("one", "report", b"a"))


def test_damaged_stage_never_becomes_visible(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    staged = store.stage("one", "data", b"a")
    next(tmp_path.rglob("payload")).write_bytes(b"z")
    with pytest.raises(ArtifactIntegrityError):
        store.publish(staged)
    assert not (tmp_path / "one").exists()


@pytest.mark.parametrize("committed", [False, True])
def test_publication_retry_is_safe_even_if_acknowledgment_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    store = LocalArtifactStore(tmp_path)
    staged = store.stage("one", "data", b"a")
    rename = os.rename

    def fail(src: Path, dst: Path) -> None:
        if committed:
            rename(src, dst)
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        patch.setattr("os.rename", fail)
        with pytest.raises(OSError, match="injected"):
            store.publish(staged)
    assert (tmp_path / "one").exists() == committed
    assert store.publish(store.stage("one", "data", b"a")) == staged.ref


@pytest.mark.parametrize("key", ["", ".", "..", "../escape", "/abs", "a/b", "a\\b", ".stage"])
def test_id_cannot_escape_or_address_staging(tmp_path: Path, key: str) -> None:
    store = LocalArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError):
        store.stage(key, "weights", b"abc")
    with pytest.raises(ValueError):
        store.resolve(key)
    assert not list(tmp_path.iterdir())


def test_wrong_reference_is_rejected(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    ref = store.publish(store.stage("one", "data", b"abc"))
    other = LocalArtifactStore(tmp_path / "other")
    other.publish(other.stage("one", "data", b"abc"))
    with pytest.raises(ArtifactIntegrityError):
        other.read(ref)
    with pytest.raises(ArtifactIntegrityError):
        store.verify(ref.model_copy(update={"kind": "other"}))
    directory = tmp_path / "one"
    directory.symlink_to(directory.rename(tmp_path / "external"))
    with pytest.raises(ArtifactIntegrityError):
        store.read(ref)
