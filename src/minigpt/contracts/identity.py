"""Portable schema v1. JSON files must state their version, including nested records."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class CompatibilityError(ValueError):
    """A persisted record cannot be used by this version or with the selected inputs."""


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def check_version(cls, version: object) -> object:
        if type(version) is not int or version != 1:
            raise ValueError(f"{cls.__name__} requires schema_version 1, received {version!r}")
        return version

    @model_validator(mode="after")
    def require_version(self, info: ValidationInfo) -> Self:
        if info.mode == "json" and "schema_version" not in self.model_fields_set:
            raise ValueError("Missing schema_version")
        return self


T = TypeVar("T", bound=Contract)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise CompatibilityError("Duplicate JSON keys")
    return obj


def load_json(cls: type[T], raw: bytes) -> T:
    try:
        # Pydantic accepts duplicate keys. Reject ambiguous inputs before schema validation.
        json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        return cls.model_validate_json(raw)
    except ValueError as exc:
        raise CompatibilityError(f"Invalid {cls.__name__}: {exc}") from exc


def load_config(cls: type[T], path: Path) -> T:
    try:
        return load_json(cls, path.read_bytes())
    except CompatibilityError as exc:
        raise CompatibilityError(f"{path}: {exc}") from exc


def canonical_bytes(value: Contract, *, include_locations: bool = True) -> bytes:
    """Sorted compact UTF-8 JSON. The wire format retains locations by default."""
    data = value.model_dump(mode="json", context={"include_locations": include_locations})
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def content_hash(value: Contract) -> str:
    """Hash the logical record, independent of where its artifacts are stored."""
    return hashlib.sha256(canonical_bytes(value, include_locations=False)).hexdigest()
