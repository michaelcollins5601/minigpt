"""Immutable references to raw bytes. Locations are transport metadata."""

import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from pydantic import (
    NonNegativeInt,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from .identity import CompatibilityError, Contract, Digest, Identifier


class ArtifactRef(Contract):
    artifact_id: Identifier
    kind: Identifier
    sha256: Digest
    size_bytes: NonNegativeInt
    uri: str
    parents: tuple[Digest, ...] = ()

    @field_validator("uri")
    @classmethod
    def validate_location(cls, value: str) -> str:
        """Manifests use relative POSIX paths, file URIs or credential-free cloud URIs."""
        parsed = urlsplit(value)
        path = unquote(parsed.path, errors="strict")
        if (
            parsed.query
            or parsed.fragment
            or parsed.username is not None
            or not path
            or "\\" in path
            or any(ord(c) < 32 for c in value + path)
            or any(part in ("", ".", "..") for part in path.removeprefix("/").split("/"))
        ):
            raise ValueError("Invalid artifact location")
        if (
            not parsed.scheme
            and not parsed.netloc
            and not path.startswith("/")
            and "%" not in value
        ):
            return value
        if parsed.scheme == "file" and not parsed.netloc and value.startswith("file:///"):
            return value
        if parsed.scheme in {"https", "az"} and parsed.hostname:
            return value
        raise ValueError("Expected a relative path, file:///, az:// or https:// URI")

    @model_serializer(mode="wrap")
    def serialize(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        fields: dict[str, Any] = handler(self)
        if info.context and not info.context.get("include_locations", True):
            fields.pop("uri", None)
        return fields

    def verify_local(self, root: Path) -> None:
        """Verify a manifest-relative file, rejecting external paths and symlink escapes."""
        if urlsplit(self.uri).scheme:
            raise CompatibilityError("Expected a relative artifact path")
        try:
            path = (root / self.uri).resolve(strict=True)
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise CompatibilityError(f"Invalid local path for {self.artifact_id}")
            with path.open("rb") as stream:
                if (
                    path.stat().st_size != self.size_bytes
                    or hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256
                ):
                    raise CompatibilityError(f"Content mismatch for {self.artifact_id}")
        except (OSError, RuntimeError) as exc:
            raise CompatibilityError(f"Cannot verify {self.artifact_id}") from exc
