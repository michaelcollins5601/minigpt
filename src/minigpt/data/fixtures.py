"""Publish and verify small, immutable reference streams on a local filesystem."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import PositiveInt

from minigpt.contracts.artifacts import ArtifactRef
from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Identifier,
    canonical_bytes,
    load_config,
)

from .codec import Codec
from .encoding import TEMPLATE_BYTES, Encoded, encode_document, encode_record, from_tokens
from .loading import Batch
from .packing import pack
from .records import Corpus
from .release import DataRelease, TinyStreamPlan, load_release
from .sampling import Recipe, Records, Span, Update, training_plan, validation_plan
from .shards import Entry, SplitIndex, deserialize, load_index, serialize


class FrozenPlan(Contract):
    algorithm: Literal["range-v1"] = "range-v1"
    recipe: Recipe
    train: tuple[Update, ...]
    validation: tuple[Update, ...]
    quick_updates: PositiveInt = 1


@dataclass(frozen=True)
class Streams:
    release: DataRelease
    train: tuple[Batch, ...]
    validation: tuple[Batch, ...]
    quick_updates: int

    def __post_init__(self) -> None:
        for batches, total in (
            (self.train, self.release.train_targets),
            (self.validation, self.release.validation_targets),
        ):
            if sum(b.scored_targets for b in batches) != total:
                raise CompatibilityError("incorrect target total")
            for batch in batches:
                batch.check_limits(self.release.vocab_size, self.release.context_length)
        if not 1 <= self.quick_updates <= len(self.validation):
            raise CompatibilityError("invalid quick validation subset")

    @property
    def quick(self) -> tuple[Batch, ...]:
        return self.validation[: self.quick_updates]


def _batches(
    records: Records, updates: tuple[Update, ...], context: int, name: str
) -> tuple[Batch, ...]:
    return tuple(pack(records, update, context, f"{name}-{i}") for i, update in enumerate(updates))


def _write(root: Path, kind: str, payload: bytes, suffix: str = "json") -> ArtifactRef:
    path = root / f"{kind}.{suffix}"
    path.write_bytes(payload)
    return ArtifactRef(
        artifact_id=kind,
        kind=kind,
        uri=path.name,
        sha256=sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )


def _entry(r: Encoded) -> Entry:
    return Entry(
        source_id=r.source_id,
        record_id=r.record_id,
        group_id=r.group_id,
        tokens=len(r.input_ids) + 1,
    )


def _stage(
    root: Path, codec: Codec, recipe: Recipe, train: Records, validation: Records
) -> DataRelease:
    plan = FrozenPlan(
        recipe=recipe, train=training_plan(train, recipe), validation=validation_plan(validation)
    )
    tokenizer = _write(root, "tokenizer", codec.to_bytes())
    template = _write(root, "template", TEMPLATE_BYTES)
    # Store each unpadded sequence only once, including its final EOS or END.
    payload = b"".join(
        serialize((*r.input_ids, r.targets[-1]), codec.vocab_size) for r in train + validation
    )
    index = SplitIndex(
        phase=recipe.phase,
        tokenizer_sha256=tokenizer.sha256,
        template_sha256=template.sha256,
        shard=_write(root, "tokens", payload, "bin"),
        train=tuple(map(_entry, train)),
        validation=tuple(map(_entry, validation)),
    )
    return DataRelease(
        provenance="synthetic-shards-v1",
        vocab_size=codec.vocab_size,
        context_length=recipe.context_length,
        targets_per_update=recipe.targets_per_update,
        train_targets=sum(
            b.scored_targets for b in _batches(train, plan.train, recipe.context_length, "train")
        ),
        validation_targets=sum(
            b.scored_targets
            for b in _batches(validation, plan.validation, recipe.context_length, "validation")
        ),
        tokenizer=tokenizer,
        template=template,
        splits=_write(root, "splits", canonical_bytes(index)),
        stream_plan=_write(root, "stream_plan", canonical_bytes(plan)),
    )


def publish(root: Path, corpus: Corpus, codec: Codec, recipe: Recipe) -> DataRelease:
    """Publish one phase per directory. Read back before atomic rename. Never overwrite."""
    codec.check_corpus(corpus)
    train = tuple(encode_record(r, codec) for r in corpus.select(recipe.phase, "train"))
    validation = tuple(encode_record(r, codec) for r in corpus.select(recipe.phase, "validation"))
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        release = _stage(stage, codec, recipe, train, validation)
        (stage / "release.json").write_bytes(canonical_bytes(release))
        open_streams(stage / "release.json")
        if root.exists():
            existing = open_streams(root / "release.json").release
            if existing.release_id != release.release_id:
                raise FileExistsError(f"conflicting release at {root}")
            return existing
        stage.rename(root)
    return release


def _read_records(root: Path, index: SplitIndex, vocab_size: int) -> tuple[Records, Records]:
    payload = (root / index.shard.uri).read_bytes()
    records = []
    start = 0
    for entry in index.train + index.validation:
        end = start + 2 * entry.tokens
        tokens = deserialize(payload[start:end], vocab_size)
        records.append(
            from_tokens(
                tokens,
                index.phase,
                source_id=entry.source_id,
                record_id=entry.record_id,
                group_id=entry.group_id,
            )
        )
        start = end
    boundary = len(index.train)
    return tuple(records[:boundary]), tuple(records[boundary:])


class _TinySplits(Contract):
    source: Identifier
    train: dict[Identifier, str]
    validation: dict[Identifier, str]


def _legacy(root: Path, release: DataRelease, codec: Codec) -> Streams:
    """Reproduce the original M1 fixture order and byte identity."""
    plan = load_config(TinyStreamPlan, root / release.stream_plan.uri)
    splits = load_config(_TinySplits, root / release.splits.uri)
    if not codec.is_tiny or set(splits.train.values()) & set(splits.validation.values()):
        raise CompatibilityError("unexpected legacy codec or overlapping content")

    def assemble(
        texts: dict[str, str], updates: tuple[tuple[str, ...], ...], name: str
    ) -> tuple[Batch, ...]:
        names = tuple(key for keys in updates for key in keys)
        if set(names) != set(texts) or len(names) != len(texts):
            raise CompatibilityError("tiny record membership mismatch")
        records = tuple(
            encode_document(texts[key], codec, source_id=splits.source, record_id=key, group_id=key)
            for key in names
        )
        if any(len(r.targets) != plan.targets_per_document for r in records):
            raise CompatibilityError("tiny document size mismatch")
        spans = iter(
            Span(index=i, pass_number=1, start=0, length=len(r.targets))
            for i, r in enumerate(records)
        )
        ranges = tuple(tuple(next(spans) for _ in keys) for keys in updates)
        return _batches(records, ranges, release.context_length, name)

    return Streams(
        release,
        assemble(splits.train, plan.train_updates, "train"),
        assemble(splits.validation, (plan.validation,), "validation"),
        1,
    )


def open_streams(path: Path) -> Streams:
    """Reconstruct and check the entire synthetic plan before exposing a batch."""
    root = path.parent
    release = load_release(path)
    codec = Codec.from_bytes((root / release.tokenizer.uri).read_bytes())
    if (
        codec.vocab_size != release.vocab_size
        or (root / release.template.uri).read_bytes() != TEMPLATE_BYTES
    ):
        raise CompatibilityError("incompatible vocabulary or template")
    if release.provenance == "tiny-synthetic":
        return _legacy(root, release, codec)
    if release.provenance != "synthetic-shards-v1":
        raise CompatibilityError("expected a synthetic data release")
    index = load_index(root, release.splits, release.tokenizer.sha256, release.template.sha256)
    plan = load_config(FrozenPlan, root / release.stream_plan.uri)
    train, validation = _read_records(root, index, release.vocab_size)
    if (
        plan.recipe.phase != index.phase
        or plan.recipe.context_length != release.context_length
        or plan.recipe.targets_per_update != release.targets_per_update
        or plan.train != training_plan(train, plan.recipe)
        or plan.validation != validation_plan(validation)
    ):
        raise CompatibilityError("stream plan does not reproduce the indexed release")
    return Streams(
        release,
        _batches(train, plan.train, release.context_length, "train"),
        _batches(validation, plan.validation, release.context_length, "validation"),
        plan.quick_updates,
    )
