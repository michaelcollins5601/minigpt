"""Build the offline M2b synthetic PT, SFT and validation fixtures without torch."""

import argparse
from collections import Counter
from pathlib import Path

from minigpt.data.codec import Codec
from minigpt.data.encoding import encode_record
from minigpt.data.fixtures import publish
from minigpt.data.preparation import JsonSource, prepare
from minigpt.data.records import Corpus
from minigpt.data.sampling import Allocation, Recipe
from minigpt.data.tasks import freeze_tasks


def one_pass(corpus: Corpus, codec: Codec) -> Recipe:
    """Assign exactly one pass by weighting each source by its eligible target count."""
    counts: Counter[str] = Counter()
    for record in corpus.select("pt", "train"):
        counts[record.source_id] += len(encode_record(record, codec).targets)
    return Recipe(
        phase="pt",
        context_length=128,
        targets_per_update=64,
        sources=tuple(Allocation(source_id=k, weight=v) for k, v in sorted(counts.items())),
        checkpoints=(counts.total(),),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("configs/data/synthetic.json"))
    args = parser.parse_args()
    corpus = prepare(JsonSource(args.source))
    codec = Codec.fit(corpus)
    print(
        f"Vocabulary {codec.vocab_size}, retained {len(corpus.records)}, excluded {len(corpus.excluded)}"
    )
    for recipe in (
        one_pass(corpus, codec),
        Recipe(phase="sft", context_length=128, targets_per_update=8),
    ):
        release = publish(args.output / recipe.phase, corpus, codec, recipe)
        print(
            f"{recipe.phase} {release.release_id} train={release.train_targets} validation={release.validation_targets}"
        )
    print("Validation tasks", freeze_tasks(args.output / "validation", corpus))
    print(
        "Synthetic local-only tasks", freeze_tasks(args.output / "local-only", corpus, heldout=True)
    )


if __name__ == "__main__":
    main()
