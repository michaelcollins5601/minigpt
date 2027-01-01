"""Local, scripted replies until an inference provider is available."""

import asyncio
import re
from collections.abc import AsyncIterator

MOON = "The moon fell into the lake last night.\nBy morning, every fish knew how to glow."
EXAMPLES = (
    ("The moon and the lake", 0, (
        "Write a two-line story about the moon.", MOON,
        "What would you call it?", "Borrowed Light",
    )),
    ("A quiet morning", 0, (
        "Describe a quiet morning.",
        "The kettle hums. Light slips through the curtains, and a sparrow hops across the sill.",
    )),
    ("A name for my cat", 0, (
        "I have a grey kitten. What should I call her?",
        "How about Misty? It suits her soft grey coat.",
    )),
    ("A walk in the woods", 1, (
        "What can I listen for in the woods?",
        "Listen for birds in the trees, leaves under your feet, and the sound of a nearby stream.",
    )),
    ("Learning to sail", 1, (
        "What is a sail for?",
        "A sail catches the wind and helps move the boat.",
    )),
)


def reply(history: list[str]) -> str:
    prompt = history[-1].casefold()
    for _, _, lines in EXAMPLES:
        if prompt == lines[0].casefold():
            return lines[1]
    if "moon" in prompt:
        return MOON
    if any("moon" in line.casefold() for line in history[:-1]):
        if "call it" in prompt or "title" in prompt:
            return "Borrowed Light"
        if "continue" in prompt or "next" in prompt:
            return "A silver ripple crossed the lake, and the moon found its way home."
    if re.search(r"\b(hi|hello|hey)\b", prompt):
        return "Hello! What would you like to talk about?"
    if "story" in prompt:
        return "A little bird planted a seed. By spring, she had a new branch to sing from."
    return "This is a demo reply. Try asking me for a two-line story about the moon."


def alternate(answer: str) -> str:
    return {
        MOON: "The moon went fishing in a pond.\nIt caught its own reflection.",
        "Borrowed Light": "The Lake of Stars",
        EXAMPLES[1][2][1]: "A first ray of sunlight finds a cup of tea by the window.",
        EXAMPLES[2][2][1]: "I would call her Pebble, like a small grey stone.",
        EXAMPLES[3][2][1]: "Listen for the tapping of a woodpecker high in the branches.",
        EXAMPLES[4][2][1]: "The wind pushes against a sail to move a boat across the water.",
        "Hello! What would you like to talk about?": "Hi there! How is your day going?",
    }.get(answer, "Here’s another demo reply. Would you like a short story?")


async def generate(
    history: list[str], stop: asyncio.Event, previous: str | None = None
) -> AsyncIterator[str]:
    answer = reply(history)
    if answer == previous:
        answer = alternate(answer)
    for piece in re.findall(r"\s*\S+", answer):
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.11)
            return
        except TimeoutError:
            yield piece
