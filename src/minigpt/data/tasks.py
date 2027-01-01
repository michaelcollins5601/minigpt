"""Frozen role-tagged tasks for synthetic evaluation, outside the training reader."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from minigpt.contracts.identity import (
    CompatibilityError,
    Contract,
    Identifier,
    canonical_bytes,
    content_hash,
    load_config,
)
from minigpt.contracts.messages import Message

from .records import Corpus


class ChatTask(Contract):
    task_id: Identifier
    group_id: Identifier
    source_id: Identifier
    history: tuple[Message, ...]
    expected: str = Field(min_length=1)
    protocol: Literal["fixture-greedy-v1"] = "fixture-greedy-v1"

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        if len(self.history) % 2 != 1 or any(
            m.role != ("assistant" if i % 2 else "user") for i, m in enumerate(self.history)
        ):
            raise ValueError("a task requires alternating roles ending in a user prompt")
        return self


class ChatSuite(Contract):
    purpose: Literal["validation", "local-heldout"]
    tasks: tuple[ChatTask, ...] = Field(min_length=1)


def freeze_tasks(root: Path, corpus: Corpus, *, heldout: bool = False) -> Path:
    """Call separately with a private destination for the simulated held-out set."""
    records = corpus.select("sft", "heldout" if heldout else "validation")
    suite = ChatSuite(
        purpose="local-heldout" if heldout else "validation",
        tasks=tuple(
            ChatTask(
                task_id=r.record_id,
                group_id=r.group_id,
                source_id=r.source_id,
                history=r.messages[:-1],
                expected=r.messages[-1].text,
            )
            for r in sorted(records, key=lambda r: r.record_id)
        ),
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f"{content_hash(suite)}.json"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(canonical_bytes(suite))
    if _verified(path) != suite:
        raise CompatibilityError("task suite mismatch")
    return path


def _verified(path: Path) -> ChatSuite:
    suite = load_config(ChatSuite, path)
    if path.stem != content_hash(suite):
        raise CompatibilityError("incorrect task suite identity")
    return suite


def open_validation_tasks(path: Path) -> tuple[ChatTask, ...]:
    suite = _verified(path)
    if suite.purpose != "validation":
        raise CompatibilityError("ordinary validation cannot use held-out tasks")
    return suite.tasks
