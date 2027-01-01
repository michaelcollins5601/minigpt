"""Synchronous, replayable reader. A failed attempt never advances the stream."""

from typing import Literal

from minigpt.contracts.identity import CompatibilityError, content_hash

from .fixtures import Streams
from .loading import Batch, Cursor


class BatchReader:
    def __init__(
        self,
        streams: Streams,
        split: Literal["train", "validation"] = "train",
        *,
        restore: Cursor | None = None,
    ):
        if split not in ("train", "validation"):
            raise ValueError("expected train or validation")
        self._batches = streams.train if split == "train" else streams.validation
        self._release = streams.release
        # The fixture fits in RAM. Reconstruct authoritative counters even on restore.
        cursors = []
        total = assistant = stops = 0
        for index in range(len(self._batches) + 1):
            batch = self._batches[index] if index < len(self._batches) else None
            cursors.append(
                Cursor(
                    release_id=self._release.release_id,
                    stream_plan_id=self._release.stream_plan.sha256,
                    split=split,
                    phase=self._batches[0].phase,
                    next_update_index=index,
                    next_update_fingerprint=content_hash(batch) if batch else None,
                    total_scored_targets=total,
                    assistant_content_targets=assistant,
                    learned_stop_targets=stops,
                )
            )
            if batch:
                total += batch.scored_targets
                assistant += batch.assistant_content_targets
                stops += batch.learned_stop_targets
        self._cursors = tuple(cursors)
        self._index = 0
        if restore is not None:
            index = restore.next_update_index
            if not 0 <= index < len(self._cursors) or restore != self._cursors[index]:
                raise CompatibilityError("cursor does not match a verified update boundary")
            self._index = index

    @property
    def cursor(self) -> Cursor:
        return self._cursors[self._index]

    def read_batch(self) -> tuple[Batch, Cursor]:
        if self._index == len(self._batches):
            raise StopIteration
        batch = self._batches[self._index]
        after = self._cursors[self._index + 1]
        batch.check_progress(self._release, self.cursor, after)
        return batch, after

    def commit(self, after: Cursor) -> None:
        if self._index == len(self._batches) or after != self._cursors[self._index + 1]:
            raise CompatibilityError("stale or incorrect update cursor")
        self._index += 1
