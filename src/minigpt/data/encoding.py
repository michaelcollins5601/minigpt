"""One complete shifted segment per record. The engine must not shift labels again."""

from typing import Self

from pydantic import model_validator

from minigpt.contracts.identity import Contract, Identifier
from minigpt.contracts.messages import Message

from .codec import ASSISTANT, BOS, END, EOS, OFFSET, USER, Codec
from .loading import Phase, TargetKind
from .records import Record

# Preserve the original tiny-dialogue-v1 template identity outside the source checkout.
TEMPLATE_BYTES = b"""{
  "schema_version": 1,
  "template_id": "tiny-dialogue-v1",
  "document": ["bos", "content", "eos"],
  "conversation_prefix": ["bos"],
  "turn": ["role", "content", "end"]
}
"""


def _labels(
    tokens: tuple[int, ...], phase: Phase
) -> tuple[tuple[int, ...], tuple[TargetKind, ...]]:
    if tokens[:1] != (BOS,) or any(i < 0 or i > 65535 for i in tokens):
        raise ValueError("expected BOS and uint16 tokens")
    if phase == "pt":
        if len(tokens) < 3 or tokens[-1] != EOS or min(tokens[1:-1]) < OFFSET:
            raise ValueError("expected one document with content and EOS")
        content: TargetKind = "pt_content"
        return tokens[1:], (content,) * (len(tokens) - 2) + ("pt_eos",)

    kinds: list[TargetKind] = []
    role, index = USER, 1
    while index < len(tokens):
        if tokens[index] != role:
            raise ValueError("expected alternating user and assistant")
        kinds.append("ignored")
        index += 1
        start = index
        while index < len(tokens) and tokens[index] >= OFFSET:
            kinds.append("assistant_content" if role == ASSISTANT else "ignored")
            index += 1
        if index == start or index == len(tokens) or tokens[index] != END:
            raise ValueError("expected nonempty turn followed by END")
        kinds.append("assistant_end" if role == ASSISTANT else "ignored")
        index += 1
        role = ASSISTANT if role == USER else USER
    if role != USER or not kinds:
        raise ValueError("conversation must end with an assistant answer")
    return tuple(
        -100 if k == "ignored" else t for k, t in zip(kinds, tokens[1:], strict=True)
    ), tuple(kinds)


class Encoded(Contract):
    source_id: Identifier
    record_id: Identifier
    group_id: Identifier
    phase: Phase
    input_ids: tuple[int, ...]
    targets: tuple[int, ...]
    target_kind: tuple[TargetKind, ...]

    @model_validator(mode="after")
    def validate_segment(self) -> Self:
        stop = EOS if self.phase == "pt" else END
        if (self.targets, self.target_kind) != _labels((*self.input_ids, stop), self.phase):
            raise ValueError("labels do not match the complete segment")
        return self


def from_tokens(
    tokens: tuple[int, ...], phase: Phase, *, source_id: str, record_id: str, group_id: str
) -> Encoded:
    targets, kinds = _labels(tokens, phase)
    return Encoded(
        source_id=source_id,
        record_id=record_id,
        group_id=group_id,
        phase=phase,
        input_ids=tokens[:-1],
        targets=targets,
        target_kind=kinds,
    )


def encode_document(
    text: str, codec: Codec, *, source_id: str, record_id: str, group_id: str
) -> Encoded:
    return from_tokens(
        (BOS, *codec.encode(text), EOS),
        "pt",
        source_id=source_id,
        record_id=record_id,
        group_id=group_id,
    )


def _turns(messages: tuple[Message, ...], codec: Codec) -> tuple[int, ...]:
    tokens = [BOS]
    for i, message in enumerate(messages):
        if message.role != ("user" if i % 2 == 0 else "assistant") or not message.text.strip():
            raise ValueError("expected nonempty alternating messages")
        tokens.append(USER if message.role == "user" else ASSISTANT)
        tokens.extend(codec.encode(message.text))
        tokens.append(END)
    return tuple(tokens)


def encode_prompt(messages: tuple[Message, ...], codec: Codec) -> tuple[int, ...]:
    if not messages or messages[-1].role != "user":
        raise ValueError("prompt must end with a user request")
    return (*_turns(messages, codec), ASSISTANT)


def encode_dialogue(
    messages: tuple[Message, ...], codec: Codec, *, source_id: str, record_id: str, group_id: str
) -> Encoded:
    return from_tokens(
        _turns(messages, codec), "sft", source_id=source_id, record_id=record_id, group_id=group_id
    )


def encode_record(record: Record, codec: Codec) -> Encoded:
    ids = dict(source_id=record.source_id, record_id=record.record_id, group_id=record.group_id)
    if record.text is not None:
        return encode_document(record.text, codec, **ids)
    return encode_dialogue(record.messages, codec, **ids)
