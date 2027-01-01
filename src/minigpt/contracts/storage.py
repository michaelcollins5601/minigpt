"""Provider-neutral operations on immutable, verified artifacts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from .artifacts import ArtifactRef
from .identity import CompatibilityError


class ArtifactConflictError(CompatibilityError):
    """An immutable artifact ID is already bound to a different reference."""


class ArtifactIntegrityError(CompatibilityError):
    """An artifact is incomplete, corrupted or inconsistent with its reference."""


@dataclass(frozen=True, slots=True)
class StagedArtifact:
    """Temporary upload handle. Its reference becomes readable only on publication."""

    staging_id: UUID
    ref: ArtifactRef


class ArtifactStore(Protocol):
    def stage(
        self,
        artifact_id: str,
        kind: str,
        source: bytes | Path,
        *,
        parents: tuple[str, ...] = (),
    ) -> StagedArtifact: ...

    def publish(self, staged: StagedArtifact) -> ArtifactRef: ...

    def resolve(self, artifact_id: str) -> ArtifactRef: ...

    def verify(self, ref: ArtifactRef) -> None: ...

    def read(self, ref: ArtifactRef) -> bytes: ...
