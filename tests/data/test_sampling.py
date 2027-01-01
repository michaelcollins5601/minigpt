from collections import Counter

import pytest

from minigpt.contracts.messages import Message
from minigpt.data.codec import Codec
from minigpt.data.encoding import encode_dialogue, encode_document
from minigpt.data.packing import microbatches, pack
from minigpt.data.sampling import (
    Allocation,
    Recipe,
    Span,
    continuation_end,
    quotas,
    training_plan,
)


def doc(name, text, source="a"):
    return encode_document(text, Codec.tiny(), source_id=source, record_id=name, group_id=name)


def test_aligned_boundaries_and_padding():
    records = (doc("a", "AB"), doc("b", "C", "b"), doc("c", "DEFGH"))
    spans = tuple(
        Span(index=i, pass_number=1, start=0, length=len(r.targets)) for i, r in enumerate(records)
    )
    batch = pack(records, spans, 6, "pt")
    assert batch.input_ids == ((1, 71, 72, 1, 73, 1), (74, 75, 76, 77, 78, 0))
    assert batch.targets == ((71, 72, 2, 73, 2, 74), (75, 76, 77, 78, 2, -100))
    assert batch.segment_ids == ((0, 0, 0, 1, 1, 2), (0, 0, 0, 0, 0, -1))
    assert batch.position_ids == ((0, 1, 2, 0, 1, 0), (0, 1, 2, 3, 4, 0))
    assert batch.scored_targets_by_source == {"a": 9, "b": 2}
    assert batch.learned_stop_targets == 3
    assert batch.sources[0][-1].occurrence_id != batch.sources[1][0].occurrence_id
    assert tuple(microbatches(batch, 2)) == (batch,)
    parts = tuple(microbatches(batch, 1))
    for field in (
        "input_ids",
        "targets",
        "target_kind",
        "valid_mask",
        "segment_ids",
        "position_ids",
        "sources",
    ):
        assert tuple(getattr(b, field)[0] for b in parts) == getattr(batch, field)
    with pytest.raises(ValueError):
        list(microbatches(batch, 0))


def test_exact_quotas_no_duplicate_offsets_and_partial_final_pass():
    records = (doc("a", "01234"), doc("aa", "abc"), doc("b", "az", "b"))
    sources = (
        Allocation(source_id="b", weight=1, passes=3),
        Allocation(source_id="a", weight=2, passes=2),
    )
    recipe = Recipe(
        phase="pt",
        context_length=4,
        targets_per_update=6,
        seed=13,
        sources=sources,
        checkpoints=(12, 23),
    )
    plan = training_plan(records, recipe)
    assert plan == training_plan(records, recipe)
    assert [sum(s.length for s in update) for update in plan] == [6, 6, 6, 5]
    seen = set()
    counts = Counter()
    for step, update in enumerate(plan, 1):
        batch = pack(records, update, 4, f"train-{step}")
        counts.update(batch.scored_targets_by_source)
        for span in update:
            for offset in range(span.start, span.start + span.length):
                key = (span.index, span.pass_number, offset)
                if span.pass_number > 1:
                    for i, r in enumerate(records):
                        if r.source_id == records[span.index].source_id:
                            assert all(
                                (i, span.pass_number - 1, t) in seen for t in range(len(r.targets))
                            )
                assert key not in seen
                seen.add(key)
        if step == 2:
            assert counts == {"a": 8, "b": 4}
    assert counts == {"a": 15, "b": 8}
    assert len(seen) == 23
    with pytest.raises(ValueError, match="pass coverage"):
        training_plan(records, recipe.model_copy(update={"checkpoints": (30,)}))
    with pytest.raises(ValueError, match="source coverage"):
        training_plan(records[:-1], recipe)
    with pytest.raises(ValueError, match="duplicate"):
        training_plan(records + records, recipe)


def test_stable_remainders_and_monotonic_checkpoint_guard():
    sources = tuple(Allocation(source_id=k, weight=1) for k in ("b", "c", "a"))
    assert quotas(2, sources) == {"a": 1, "b": 1, "c": 0}
    # Largest remainder allocation can lose a seat when the total increases.
    recipe = Recipe(
        phase="pt",
        context_length=4,
        targets_per_update=1,
        checkpoints=(4, 5),
        sources=tuple(
            Allocation(source_id=k, weight=w) for k, w in zip("abc", (5, 3, 1), strict=True)
        ),
    )
    with pytest.raises(ValueError, match="decreasing"):
        training_plan(tuple(doc(k, "xyz", k) for k in "abc"), recipe)


def test_increment_limit_and_absolute_cap():
    parent = 3_000_008_704
    for _ in range(10):
        parent = continuation_end(parent, 500_000_000, 8_000_000_000, 32768)
    assert parent == 7_999_750_144
    assert continuation_end(95, 8, 100, 8) == 95
    assert continuation_end(95, 8, 100, 8, allow_short=True) == 100
    assert continuation_end(95, 3, 100, 8, allow_short=True) == 98


def test_whole_sft_groups_and_assistant_budget():
    records = tuple(
        encode_dialogue(
            (Message(role="user", text="u"), Message(role="assistant", text="x")),
            Codec.tiny(),
            source_id="s",
            record_id=name,
            group_id=name[0],
        )
        for name in ("a1", "b1", "a2")
    )
    recipe = Recipe(phase="sft", context_length=8, targets_per_update=1)
    first, second = training_plan(records, recipe)
    assert [s.index for s in first] == [0, 2]
    assert [s.index for s in second] == [1]
    batch = pack(records, first, 8, "sft")
    assert batch.targets == ((-100, -100, -100, -100, 126, 5),) * 2
    assert batch.scored_targets == 4 and batch.assistant_content_targets == 2
    assert batch.valid_input_tokens == 12
    with pytest.raises(ValueError, match="complete"):
        pack(records, first, 5, "sft")
