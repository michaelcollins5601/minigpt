"""Build right-padded logical updates without crossing attention boundaries."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from .loading import Batch, Source, TargetKind
from .sampling import Records, Update


@dataclass
class _Row:
    tokens: list[int] = field(default_factory=list)
    targets: list[int] = field(default_factory=list)
    kinds: list[TargetKind] = field(default_factory=list)
    segments: list[int] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


def pack(records: Records, update: Update, context: int, update_id: str) -> Batch:
    if context <= 0 or not update:
        raise ValueError("packing requires a nonempty update and positive context")
    rows = [_Row()]
    phase = records[update[0].index].phase
    for span in update:
        record = records[span.index]
        if record.phase != phase or span.start + span.length > len(record.input_ids):
            raise ValueError("invalid record range or phase")
        if phase == "sft" and (
            span.start or span.length != len(record.input_ids) or span.length > context
        ):
            raise ValueError("SFT requires complete conversations that fit in context")
        row = rows[-1]
        start = span.start
        end = start + span.length
        while start < end:
            if len(row.tokens) == context or (
                phase == "sft" and len(row.tokens) + span.length > context
            ):
                row = _Row()
                rows.append(row)
            stop = min(end, start + context - len(row.tokens))
            row.tokens.extend(record.input_ids[start:stop])
            row.targets.extend(record.targets[start:stop])
            row.kinds.extend(record.target_kind[start:stop])
            row.segments.extend([len(row.sources)] * (stop - start))
            row.positions.extend(range(stop - start))
            row.sources.append(
                Source(
                    source_id=record.source_id,
                    record_id=record.record_id,
                    group_id=record.group_id,
                    occurrence_id=f"r{span.index}-p{span.pass_number}-t{start}",
                )
            )
            start = stop

    width = max(len(row.tokens) for row in rows)
    for row in rows:
        missing = width - len(row.tokens)
        row.tokens.extend([0] * missing)
        row.targets.extend([-100] * missing)
        row.kinds.extend(["ignored"] * missing)
        row.positions.extend([0] * missing)
        row.segments.extend([-1] * missing)
    return Batch(
        logical_update_id=update_id,
        phase=phase,
        input_ids=tuple(tuple(r.tokens) for r in rows),
        targets=tuple(tuple(r.targets) for r in rows),
        target_kind=tuple(tuple(r.kinds) for r in rows),
        segment_ids=tuple(tuple(r.segments) for r in rows),
        valid_mask=tuple(tuple(i >= 0 for i in r.segments) for r in rows),
        position_ids=tuple(tuple(r.positions) for r in rows),
        sources=tuple(tuple(r.sources) for r in rows),
    )


def microbatches(batch: Batch, rows: int) -> Iterator[Batch]:
    """Slice only the batch dimension. Progress belongs to the parent update."""
    if rows <= 0:
        raise ValueError("expected a positive row count")
    for start in range(0, batch.shape[0], rows):
        part = slice(start, start + rows)
        yield Batch(
            logical_update_id=batch.logical_update_id,
            phase=batch.phase,
            input_ids=batch.input_ids[part],
            position_ids=batch.position_ids[part],
            segment_ids=batch.segment_ids[part],
            valid_mask=batch.valid_mask[part],
            targets=batch.targets[part],
            target_kind=batch.target_kind[part],
            sources=batch.sources[part],
        )
