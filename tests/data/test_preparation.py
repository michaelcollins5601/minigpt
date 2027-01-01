from dataclasses import dataclass
from pathlib import Path

import pytest

from minigpt.data.preparation import JsonSource, prepare
from minigpt.data.records import Location, RawRecord, Turn

SOURCE = JsonSource(Path(__file__).parents[2] / "configs/data/synthetic.json")


@dataclass
class Rows:
    rows: list[RawRecord]

    def read(self):
        return iter(self.rows)


def row(key, text=None, *, split="train", family=None, turns=(), source="demo"):
    return RawRecord(
        location=Location(source_id=source, revision="v1", row_id=key, split=split),
        text=text,
        turns=tuple(Turn(speaker=speaker, text=value) for speaker, value in turns),
        family_id=family,
    )


def test_end_to_end_synthetic_retry_and_order():
    result = prepare(SOURCE)
    rows = list(SOURCE.read())
    assert result == prepare(Rows([*reversed(rows), *rows]))
    assert len(result.select("pt", "train")) == 6
    assert len(result.select("sft", "train")) == 3
    assert len(result.select("sft", "heldout")) == 1
    assert sorted(item.reason for item in result.excluded) == ["duplicate", "empty", "roles"]
    correction = next(r for r in result.records if r.location.row_id == "correction")
    assert [m.role for m in correction.messages] == ["user", "assistant"] * 2
    assert correction.messages[2].text == "I meant Eve. Who is my cat?"
    with pytest.raises(ValueError, match="conflict"):
        prepare(Rows([rows[0], rows[0].model_copy(update={"text": "Changed"})]))


def test_normalization_and_screening():
    result = prepare(
        Rows(
            [
                row("a", "  cafe\u0301 \r\n\r\nA\t  <assistant>!  "),
                row("b", "bad\x00data"),
                row("c", " \n "),
                row("d", turns=[("user", "No answer")]),
                row("e", turns=[("system", "Denied."), ("assistant", "Yes.")]),
                row("f", "a", turns=[("user", "and")]),
                row("g", turns=[("user", "Nice"), ("assistant", " ")]),
            ]
        )
    )
    assert [r.text for r in result.records] == ["café\n\nA <assistant>!"]
    assert {r.location.row_id: r.reason for r in result.excluded} == {
        "b": "control",
        "c": "empty",
        "d": "roles",
        "e": "roles",
        "f": "format",
        "g": "empty",
    }


def test_transitive_family_near_duplicate_and_exact_cross_source():
    text = " ".join(f"word{i}" for i in range(30))
    rows = [
        row("one", "A related article.", family="article"),
        row("two", text, family="article"),
        row("three", text + " extra", source="other", split="validation"),
        row("four", text.upper() + " extra", source="third", split="heldout"),
        row("five", "Different story.", family="else"),
    ]
    result = prepare(Rows(rows))
    assert [r.location.row_id for r in result.select("pt", "train")] == ["five"]
    assert not result.select("pt", "validation")
    assert [r.location.row_id for r in result.select("pt", "heldout")] == ["four"]
    assert len({r.group_id for r in result.excluded}) == 1
    assert result == prepare(Rows(rows[::-1]))


def test_reserve_whole_sft_family_and_related_story():
    rows = [
        row("a", "A girl sailed home."),
        row(
            "b",
            turns=[("user", "Tell a story."), ("assistant", "A girl sailed home.")],
            family="tree",
        ),
        row(
            "c",
            turns=[("user", "Tell a story."), ("assistant", "A cat sat on a mat.")],
            family="tree",
        ),
        row("d", "The original prompt.", family="tree"),
    ]
    result = prepare(Rows(rows))
    assert not result.select("pt", "train")
    assert len(result.select("sft", "train")) == 2
    assert len({r.group_id for r in result.records}) == 1


def test_invalid_holdout_does_not_release_related_training_rows():
    rows = [
        row("a", "A linked training paragraph.", family="page"),
        row("b", " ", family="page", split="validation"),
        row("c", "A linked training paragraph.", source="new"),
    ]
    result = prepare(Rows(rows))
    assert not result.records
    assert sorted(r.reason for r in result.excluded) == ["empty", "reserved", "reserved"]


def test_same_words_different_turn_boundaries_keep_distinct_dialogues():
    rows = [
        row("a", turns=[("user", "What is red?"), ("assistant", "A red apple.")]),
        row("b", turns=[("user", "What is red? A"), ("assistant", "red apple.")]),
    ]
    result = prepare(Rows(rows))
    assert len(result.records) == 2
    assert result.records[0].group_id == result.records[1].group_id
