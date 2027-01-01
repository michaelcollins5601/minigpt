"""Reference contracts for a complete logical update, before microbatch slicing."""

from typing import Literal, Self

from pydantic import NonNegativeInt, model_validator

from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Digest,
    Identifier,
    content_hash,
)
from minigpt.contracts.inputs import IntRows, TokenInputs

from .release import DataRelease

Phase = Literal["pt", "sft"]
TargetKind = Literal["ignored", "pt_content", "pt_eos", "assistant_content", "assistant_end"]


class Cursor(Contract):
    """Version 1 indexes a frozen plan. A null fingerprint marks end of stream."""

    release_id: Digest
    stream_plan_id: Digest
    split: Literal["train", "validation"]
    phase: Phase
    next_update_index: NonNegativeInt
    next_update_fingerprint: Digest | None
    total_scored_targets: NonNegativeInt
    assistant_content_targets: NonNegativeInt
    learned_stop_targets: NonNegativeInt

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.phase == "pt":
            if (
                self.assistant_content_targets
                or self.learned_stop_targets > self.total_scored_targets
            ):
                raise ValueError("invalid PT cursor counts")
        elif (
            self.assistant_content_targets + self.learned_stop_targets != self.total_scored_targets
        ):
            raise ValueError("invalid SFT cursor counts")
        return self


class Source(Contract):
    source_id: Identifier
    record_id: Identifier
    group_id: Identifier
    occurrence_id: Identifier


class Batch(TokenInputs):
    """Already shifted once. Each row has one source entry per independent segment."""

    logical_update_id: Identifier
    phase: Phase
    targets: IntRows
    target_kind: tuple[tuple[TargetKind, ...], ...]
    sources: tuple[tuple[Source, ...], ...]

    @property
    def valid_input_tokens(self) -> int:
        return sum(row.count(True) for row in self.valid_mask)

    @property
    def scored_targets_by_source(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for segments, labels, sources in zip(
            self.segment_ids, self.targets, self.sources, strict=True
        ):
            for segment, label in zip(segments, labels, strict=True):
                if label != -100:
                    source = sources[segment].source_id
                    counts[source] = counts.get(source, 0) + 1
        return counts

    @property
    def scored_targets(self) -> int:
        return sum(token != -100 for row in self.targets for token in row)

    @property
    def assistant_content_targets(self) -> int:
        return sum(row.count("assistant_content") for row in self.target_kind)

    @property
    def learned_stop_targets(self) -> int:
        return sum(row.count("pt_eos") + row.count("assistant_end") for row in self.target_kind)

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        content, stop, stop_id = (
            ("pt_content", "pt_eos", 2)
            if self.phase == "pt"
            else ("assistant_content", "assistant_end", 5)
        )
        for b, (segments, labels, kinds, sources) in enumerate(
            zip(self.segment_ids, self.targets, self.target_kind, self.sources, strict=True)
        ):
            if len(sources) != max(segments) + 1:
                raise ValueError("each segment requires one source")
            for i, (segment, target, kind) in enumerate(zip(segments, labels, kinds, strict=True)):
                if kind == "ignored":
                    if target != -100 or (segment != -1 and self.phase == "pt"):
                        raise ValueError("ignored labels require -100 and padding or SFT context")
                    continue
                if segment == -1 or not (
                    (kind == content and target >= 6) or (kind == stop and target == stop_id)
                ):
                    raise ValueError("target disagrees with its kind, phase or padding")
                if i + 1 < len(segments) and segments[i + 1] == segment:
                    if target != self.input_ids[b][i + 1] or kind == "pt_eos":
                        raise ValueError("target must predict the next token in its segment")
        if not self.scored_targets:
            raise ValueError("logical update has no scored targets")
        return self

    def check_progress(self, release: DataRelease, before: Cursor, after: Cursor) -> None:
        """Check the proposed transition without mutating the committed cursor."""
        self.check_limits(release.vocab_size, release.context_length)
        if any(max(row) >= release.vocab_size for row in self.targets):
            raise CompatibilityError("target ID outside vocabulary")
        for cursor in (before, after):
            if (
                cursor.release_id != release.release_id
                or cursor.stream_plan_id != release.stream_plan.sha256
                or cursor.phase != self.phase
                or cursor.split != before.split
            ):
                raise CompatibilityError("cursor does not match the data stream")
        if before.next_update_fingerprint != content_hash(self):
            raise CompatibilityError("unexpected logical update fingerprint")
        if (
            after.next_update_index != before.next_update_index + 1
            or after.total_scored_targets != before.total_scored_targets + self.scored_targets
            or after.assistant_content_targets
            != before.assistant_content_targets + self.assistant_content_targets
            or after.learned_stop_targets != before.learned_stop_targets + self.learned_stop_targets
        ):
            raise CompatibilityError("cursor progress does not match the logical update")
        limit = release.train_targets if before.split == "train" else release.validation_targets
        if after.total_scored_targets > limit or (
            (after.total_scored_targets == limit) != (after.next_update_fingerprint is None)
        ):
            raise CompatibilityError("cursor end marker disagrees with the release target count")
