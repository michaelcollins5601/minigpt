"""Local fixture screening and exact pairwise grouping, sized for small synthetic sets."""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal, Protocol

from minigpt.contracts.identity import Contract, load_config
from minigpt.contracts.messages import Message

from .records import Corpus, Exclusion, RawRecord, Record


def _priority(row: RawRecord) -> tuple[int, bool]:
    # Complete families remain reserved even when one evaluation row fails screening.
    return ("train", "validation", "heldout").index(row.location.split), bool(row.turns)


class SourceReader(Protocol):
    def read(self) -> Iterable[RawRecord]: ...


class _Fixture(Contract):
    rows: tuple[RawRecord, ...]


@dataclass(frozen=True)
class JsonSource:
    path: Path

    def read(self) -> tuple[RawRecord, ...]:
        return load_config(_Fixture, self.path).rows


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in value.split("\n")).strip()


def _comparison(value: str) -> str:
    return " ".join(value.casefold().split())


@dataclass(frozen=True)
class _Candidate:
    raw: RawRecord
    text: str | None
    messages: tuple[Message, ...]

    @property
    def comparison(self) -> str:
        return _comparison(self.text or " ".join(m.text for m in self.messages))

    @property
    def duplicate_key(self) -> tuple[str, ...]:
        if self.text is not None:
            return (_comparison(self.text),)
        return tuple(_comparison(m.text) for m in self.messages)


def _screen(raw: RawRecord) -> _Candidate | Exclusion:
    if (raw.text is not None) == bool(raw.turns):
        return Exclusion(location=raw.location, reason="format")
    lines = (
        [_normalize(raw.text)] if raw.text is not None else [_normalize(t.text) for t in raw.turns]
    )
    if not all(lines):
        return Exclusion(location=raw.location, reason="empty")
    if any(unicodedata.category(c) == "Cc" and c != "\n" for line in lines for c in line):
        return Exclusion(location=raw.location, reason="control")
    if raw.text is not None:
        return _Candidate(raw, lines[0], ())

    invalid = Exclusion(location=raw.location, reason="roles")
    user, assistant = raw.speakers
    if not user or not assistant or user == assistant:
        return invalid
    messages: list[Message] = []
    for turn, line in zip(raw.turns, lines, strict=True):
        if turn.speaker not in raw.speakers:
            return invalid
        role: Literal["user", "assistant"] = "user" if turn.speaker == user else "assistant"
        if messages and messages[-1].role == role:
            line = messages.pop().text + " " + line
        messages.append(Message(role=role, text=line))
    if messages[0].role != "user" or messages[-1].role != "assistant":
        return invalid
    return _Candidate(raw, None, tuple(messages))


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def _related(a: _Candidate, b: _Candidate) -> bool:
    if a.raw.family_id is not None and a.raw.family_id == b.raw.family_id:
        return True
    if a.comparison == b.comparison:
        return True
    # A reserved story can also appear as a complete assistant answer.
    if bool(a.messages) != bool(b.messages):
        story, chat = (b, a) if a.messages else (a, b)
        if any(story.comparison == _comparison(m.text) for m in chat.messages[1::2]):
            return True
    left, right = _shingles(a.comparison), _shingles(b.comparison)
    return bool(left and right) and len(left & right) / len(left | right) >= 0.85


def _groups(rows: list[_Candidate]) -> Iterable[list[_Candidate]]:
    """Exhaustive five-gram Jaccard on fixtures, including transitive family edges."""
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in combinations(range(len(rows)), 2):
        if _related(rows[i], rows[j]):
            parent[root(j)] = root(i)
    groups: dict[int, list[_Candidate]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(row)
    return groups.values()


def prepare(source: SourceReader) -> Corpus:
    """Resolve explicit synthetic reservations before fitting or preparing any split."""
    unique: dict[str, RawRecord] = {}
    for raw in source.read():
        if unique.setdefault(raw.location.record_id, raw) != raw:
            raise ValueError(f"conflicting source rows at {raw.location.record_id}")

    candidates: list[_Candidate] = []
    excluded: list[Exclusion] = []
    records: list[Record] = []
    families: dict[str, tuple[int, bool]] = {}
    for key in sorted(unique):
        raw = unique[key]
        if raw.family_id is not None:
            families[raw.family_id] = max(families.get(raw.family_id, (0, False)), _priority(raw))
        outcome = _screen(raw)
        if isinstance(outcome, Exclusion):
            excluded.append(outcome)
        else:
            candidates.append(outcome)
    for group in _groups(candidates):
        group_id = hashlib.sha256(
            "".join(c.raw.location.record_id for c in group).encode()
        ).hexdigest()
        priority = max(
            families[row.raw.family_id] if row.raw.family_id else _priority(row.raw)
            for row in group
        )
        seen: set[tuple[str, ...]] = set()
        for row in group:
            location = row.raw.location
            if _priority(row.raw) != priority:
                excluded.append(Exclusion(location=location, reason="reserved", group_id=group_id))
            elif row.duplicate_key in seen:
                excluded.append(Exclusion(location=location, reason="duplicate", group_id=group_id))
            else:
                seen.add(row.duplicate_key)
                text = row.text or "\n".join(f"{m.role}: {m.text}" for m in row.messages)
                records.append(
                    Record(
                        location=location,
                        group_id=group_id,
                        text=row.text,
                        messages=row.messages,
                        content_digest=hashlib.sha256(text.encode()).hexdigest(),
                    )
                )
    return Corpus(records=tuple(records), excluded=tuple(excluded))
