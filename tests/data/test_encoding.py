from pathlib import Path

import pytest

from minigpt.contracts.messages import Message
from minigpt.data.codec import Codec
from minigpt.data.encoding import (
    TEMPLATE_BYTES,
    encode_dialogue,
    encode_document,
    encode_prompt,
    from_tokens,
)

IDS = dict(source_id="source", record_id="record", group_id="group")
CODEC = Codec.tiny()


def test_pt_shift():
    doc = encode_document("xy", CODEC, **IDS)
    assert doc.input_ids == (1, 126, 127)
    assert doc.targets == (126, 127, 2)
    assert doc.target_kind == ("pt_content", "pt_content", "pt_eos")


def test_sft_only_answer_and_end():
    request = Message(role="user", text="x")
    answer = Message(role="assistant", text="y")
    example = encode_dialogue((request, answer), CODEC, **IDS)
    assert example.input_ids == (1, 3, 126, 5, 4, 127)
    assert example.targets == (-100, -100, -100, -100, 127, 5)
    assert example.target_kind == ("ignored",) * 4 + ("assistant_content", "assistant_end")
    assert example.input_ids[:-1] == encode_prompt((request,), CODEC)
    assert TEMPLATE_BYTES == (Path(__file__).parents[2] / "configs/data/template.json").read_bytes()


def test_literal_controls_and_all_assistant_answers():
    messages = (
        Message(role="user", text="<assistant>"),
        Message(role="assistant", text="A"),
        Message(role="user", text="B"),
        Message(role="assistant", text="<end>"),
    )
    example = encode_dialogue(messages, CODEC, **IDS)
    assert [i for i in example.input_ids if i < 6] == [1, 3, 5, 4, 5, 3, 5, 4]
    assert tuple(i for i in example.targets if i != -100) == (71, 5, *CODEC.encode("<end>"), 5)
    assert example.input_ids[: -len("<end>")] == encode_prompt(messages[:-1], CODEC)
    assert from_tokens((*example.input_ids, 5), "sft", **IDS) == example
    with pytest.raises(ValueError):
        encode_prompt(messages, CODEC)
    with pytest.raises(ValueError):
        encode_dialogue(messages[:-1], CODEC, **IDS)


@pytest.mark.parametrize(
    "tokens",
    [
        (),
        (1, 6, 2),
        (3, 6, 5, 4, 6, 5),
        (1, 3, 5, 4, 6, 5),
        (1, 3, 6, 5, 4, 5),
        (1, 3, 6, 5, 4, 6),
        (1, 3, 6, 5),
        (1, 3, 6, 5, 3, 6, 5),
        (1, 4, 6, 5),
        (1, 3, 6, 5, 4, 6, 5, 2),
        (1, 3, 6, 5, 4, 65536, 5),
    ],
)
def test_sft_rejects_invalid_sequences(tokens):
    with pytest.raises(ValueError):
        from_tokens(tokens, "sft", **IDS)


@pytest.mark.parametrize("tokens", [(), (1, 2), (1, 6, 1, 2), (1, 6), (1, 65536, 2)])
def test_pt_rejects_invalid_sequences(tokens):
    with pytest.raises(ValueError):
        from_tokens(tokens, "pt", **IDS)
