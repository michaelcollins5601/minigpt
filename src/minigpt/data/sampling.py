"""Deterministic target-range plans for small in-memory reference releases."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from hashlib import sha256
from itertools import groupby, pairwise
from typing import Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from minigpt.contracts.identity import Contract, Identifier

from .encoding import Encoded
from .loading import Phase


class Allocation(Contract):
    source_id: Identifier
    weight: PositiveInt
    passes: PositiveInt = 1


class Recipe(Contract):
    """PT checkpoints are cumulative scored targets, including the exact endpoint.

    SFT uses a soft assistant-content budget and one pass over complete groups.
    """

    phase: Phase
    context_length: PositiveInt
    targets_per_update: PositiveInt
    seed: NonNegativeInt = 0
    sources: tuple[Allocation, ...] = ()
    checkpoints: tuple[PositiveInt, ...] = ()

    @model_validator(mode="after")
    def validate_policy(self) -> Self:
        if self.phase == "sft":
            if self.sources or self.checkpoints:
                raise ValueError("SFT uses a single whole-group pass")
            return self
        if not self.sources or not self.checkpoints:
            raise ValueError("PT requires sources and checkpoints")
        if len({s.source_id for s in self.sources}) != len(self.sources):
            raise ValueError("duplicate source")
        if tuple(sorted(set(self.checkpoints))) != self.checkpoints:
            raise ValueError("checkpoints must increase")
        if any(n % self.targets_per_update for n in self.checkpoints[:-1]):
            raise ValueError("only the final PT update may be short")
        return self


class Span(Contract):
    """The index is relative to its split. Offsets count aligned pairs."""

    index: NonNegativeInt
    pass_number: PositiveInt
    start: NonNegativeInt
    length: PositiveInt


Update = tuple[Span, ...]
Records = tuple[Encoded, ...]


def continuation_end(
    parent: int, increment: int, cap: int, update_size: int, *, allow_short: bool = False
) -> int:
    """Apply the incremental limit to the actual parent before rounding down."""
    if not 0 <= parent <= cap or increment <= 0 or update_size <= 0:
        raise ValueError("invalid continuation limits")
    budget = min(increment, cap - parent)
    return parent + (budget if allow_short else budget - budget % update_size)


def quotas(total: int, sources: tuple[Allocation, ...]) -> dict[str, int]:
    weights = {s.source_id: s.weight for s in sources}
    if not weights or len(weights) != len(sources) or total < 0:
        raise ValueError("expected distinct sources and a nonnegative total")
    scale = sum(weights.values())
    base = {key: weight * total // scale for key, weight in weights.items()}
    order = sorted(weights, key=lambda key: (-(weights[key] * total % scale), key))
    for key in order[: total - sum(base.values())]:
        base[key] += 1
    return base


def _passes(
    seed: int, allocation: Allocation, indices: list[int], records: Records
) -> Iterator[tuple[int, int]]:
    for number in range(1, allocation.passes + 1):
        prefix = f"{seed}:{allocation.source_id}:{number}:"
        for index in sorted(
            indices, key=lambda i: sha256((prefix + records[i].record_id).encode()).digest()
        ):
            yield number, index


def training_plan(records: Records, recipe: Recipe) -> tuple[Update, ...]:
    if not records or any(r.phase != recipe.phase for r in records):
        raise ValueError("missing records or incompatible phase")
    if len({(r.source_id, r.record_id) for r in records}) != len(records):
        raise ValueError("duplicate training record")
    if recipe.phase == "sft":
        return tuple(_groups(records, recipe.targets_per_update))

    indices: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(records):
        indices[record.source_id].append(i)
    weights = {s.source_id: s.weight for s in recipe.sources}
    if indices.keys() != weights.keys():
        raise ValueError("source coverage does not match the recipe")
    checkpoints = [(point, quotas(point, recipe.sources)) for point in recipe.checkpoints]
    for (_, previous), (_, following) in pairwise(checkpoints):
        if any(following[k] < previous[k] for k in previous):
            raise ValueError("decreasing source quota at checkpoint")
    final = checkpoints[-1][1]
    for s in recipe.sources:
        capacity = sum(len(records[i].targets) for i in indices[s.source_id])
        if capacity * s.passes < final[s.source_id]:
            raise ValueError(f"insufficient pass coverage for {s.source_id}")

    draws = {
        s.source_id: _passes(recipe.seed, s, indices[s.source_id], records) for s in recipe.sources
    }
    current = {key: next(stream) for key, stream in draws.items()}
    offsets: Counter[str] = Counter()
    used: Counter[str] = Counter()
    scale = sum(weights.values())
    position = 0
    updates: list[Update] = []
    for checkpoint, limits in checkpoints:
        while position < checkpoint:
            size = min(recipe.targets_per_update, checkpoint - position)
            spans: list[Span] = []
            filled = 0
            while filled < size:
                room = min(size - filled, recipe.context_length - filled % recipe.context_length)
                # Compare exact integer deficits. Source ID breaks ties.
                key = min(
                    (k for k in limits if used[k] < limits[k]),
                    key=lambda k: (used[k] * scale - weights[k] * (position + room), k),
                )
                number, index = current[key]
                length = len(records[index].targets)
                take = min(room, limits[key] - used[key], length - offsets[key])
                spans.append(Span(index=index, pass_number=number, start=offsets[key], length=take))
                offsets[key] += take
                used[key] += take
                filled += take
                position += take
                if offsets[key] == length and used[key] < final[key]:
                    current[key] = next(draws[key])
                    offsets[key] = 0
            updates.append(tuple(spans))
    return tuple(updates)


def _groups(records: Records, budget: int) -> Iterator[Update]:
    """Never split an SFT group. Validation uses one group per update."""
    pending: list[Span] = []
    count = 0
    order = sorted(
        range(len(records)),
        key=lambda i: (records[i].group_id, records[i].source_id, records[i].record_id),
    )
    for _, group in groupby(order, key=lambda i: records[i].group_id):
        for i in group:
            r = records[i]
            pending.append(Span(index=i, pass_number=1, start=0, length=len(r.targets)))
            count += r.target_kind.count("assistant_content")
        if count >= budget:
            yield tuple(pending)
            pending, count = [], 0
    if pending:
        yield tuple(pending)


def validation_plan(records: Records) -> tuple[Update, ...]:
    return tuple(_groups(records, 0))
