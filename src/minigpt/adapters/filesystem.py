"""Single-payload artifacts on a private, local POSIX filesystem."""

import errno
import hashlib
import os
import shutil
import stat
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import Identifier, canonical_bytes, load_json
from minigpt.contracts.storage import ArtifactConflictError, ArtifactIntegrityError, StagedArtifact

_ID = TypeAdapter(Identifier)
_FILES = {"manifest.json", "payload", "COMPLETE"}


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path: Path, source: bytes | Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    with path.open("xb") as out:
        if isinstance(source, bytes):
            out.write(source)
            digest.update(source)
        else:
            with source.open("rb") as src:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
        out.flush()
        os.fsync(out.fileno())
        return digest.hexdigest(), out.tell()


def _verify_payload(directory: Path, ref: ArtifactRef, *, read: bool = False) -> bytes:
    """Stream large files on verify. For read, verify the exact bytes returned."""
    with (directory / "payload").open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != ref.size_bytes:
            raise ArtifactIntegrityError("Unexpected payload size")
        data = stream.read() if read else b""
        digest = hashlib.sha256(data) if read else hashlib.file_digest(stream, "sha256")
        if digest.hexdigest() != ref.sha256:
            raise ArtifactIntegrityError("Unexpected payload hash")
        return data


class LocalArtifactStore:
    """One immutable namespace per root, shared by cooperative local writers.

    Staging and publication share a filesystem. POSIX rename cannot replace a
    nonempty directory, so simultaneous publishers can only create one commit.
    A missing ID raises FileNotFoundError. A damaged commit is never overwritten.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _destination(self, artifact_id: str) -> Path:
        return self.root / _ID.validate_python(artifact_id, strict=True)

    def stage(
        self,
        artifact_id: str,
        kind: str,
        source: bytes | Path,
        *,
        parents: tuple[str, ...] = (),
    ) -> StagedArtifact:
        destination = self._destination(artifact_id)
        _ID.validate_python(kind, strict=True)
        token = uuid4()
        stage = self.root / f".stage-{token.hex}"
        stage.mkdir(mode=0o700, parents=True)
        try:
            digest, size = _write(stage / "payload", source)
            ref = ArtifactRef(
                artifact_id=artifact_id,
                kind=kind,
                sha256=digest,
                size_bytes=size,
                uri=(destination / "payload").as_uri(),
                parents=parents,
            )
            manifest = canonical_bytes(ref)
            checksum, _ = _write(stage / "manifest.json", manifest)
            _write(stage / "COMPLETE", checksum.encode("ascii"))
            _sync_directory(stage)
            return StagedArtifact(token, ref)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise

    def _manifest(self, directory: Path, artifact_id: str) -> ArtifactRef:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ArtifactIntegrityError(f"Invalid artifact directory for {artifact_id}")
        entries = list(directory.iterdir())
        if {p.name for p in entries} != _FILES or any(
            not stat.S_ISREG(p.lstat().st_mode) for p in entries
        ):
            raise ArtifactIntegrityError(f"Incomplete or unsafe artifact {artifact_id}")
        raw = (directory / "manifest.json").read_bytes()
        if (directory / "COMPLETE").read_bytes() != hashlib.sha256(raw).hexdigest().encode("ascii"):
            raise ArtifactIntegrityError(f"Invalid manifest digest for {artifact_id}")
        ref = load_json(ArtifactRef, raw)
        expected_uri = (self._destination(artifact_id) / "payload").as_uri()
        if ref.artifact_id != artifact_id or ref.uri != expected_uri:
            raise ArtifactIntegrityError(f"Misplaced artifact {artifact_id}")
        return ref

    def publish(self, staged: StagedArtifact) -> ArtifactRef:
        """Read back and publish, or reconcile a duplicate or ambiguous prior write."""
        ref = staged.ref
        destination = self._destination(ref.artifact_id)
        stage = self.root / f".stage-{staged.staging_id.hex}"
        try:
            if not destination.exists() and not destination.is_symlink():
                if self._manifest(stage, ref.artifact_id) != ref:
                    raise ArtifactIntegrityError("Staged reference mismatch")
                _verify_payload(stage, ref)
                try:
                    os.rename(stage, destination)
                except OSError as exc:
                    if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
                        raise
                else:
                    _sync_directory(self.root)
                    return ref

            if self.resolve(ref.artifact_id) != ref:
                raise ArtifactConflictError(f"Conflicting artifact {ref.artifact_id}")
            _sync_directory(self.root)
            return ref
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def resolve(self, artifact_id: str) -> ArtifactRef:
        directory = self._destination(artifact_id)
        ref = self._manifest(directory, artifact_id)
        _verify_payload(directory, ref)
        return ref

    def _check(self, ref: ArtifactRef, *, read: bool) -> bytes:
        directory = self._destination(ref.artifact_id)
        if self._manifest(directory, ref.artifact_id) != ref:
            raise ArtifactIntegrityError("Published artifact differs from requested reference")
        return _verify_payload(directory, ref, read=read)

    def verify(self, ref: ArtifactRef) -> None:
        self._check(ref, read=False)

    def read(self, ref: ArtifactRef) -> bytes:
        return self._check(ref, read=True)
