"""Full-prefix token generation. The caller owns history selection and text decoding."""

from collections.abc import Callable
from typing import Literal

import torch
from pydantic import Field
from torch import Tensor

from minigpt.contracts.identity import Contract
from minigpt.contracts.inputs import TokenInputs
from minigpt.contracts.messages import GenerationResult

from .gpt import GPT


class Sampling(Contract):
    seed: int = Field(ge=0, le=2**64 - 1)
    temperature: float = Field(
        default=0.8, ge=torch.finfo(torch.float32).tiny, le=torch.finfo(torch.float32).max
    )
    top_p: float = Field(default=0.9, gt=0, le=1)


def _select(logits: Tensor, sampling: Sampling | None, rng: torch.Generator) -> int:
    if sampling is None:
        return int(logits.argmax().item())
    # Stable sorting preserves the ascending token ID order of equal logits.
    scores, ids = logits.sort(descending=True, stable=True)
    probs = torch.softmax((scores - scores[0]) / sampling.temperature, dim=0)
    if sampling.top_p < 1:
        cutoff = torch.searchsorted(probs.cumsum(0), sampling.top_p)
        probs = probs[: int(cutoff.item()) + 1]
    # multinomial accepts unnormalized weights.
    choice = torch.multinomial(probs, 1, generator=rng)
    return int(ids[choice].item())


@torch.inference_mode()
def generate_tokens(
    model: GPT,
    prompt: tuple[int, ...],
    *,
    max_new_tokens: int,
    mode: Literal["chat", "pt"] = "chat",
    sampling: Sampling | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> GenerationResult:
    """Greedy unless sampling is supplied. A terminal stop ID counts toward the limit."""
    config = model.config
    if (
        not prompt
        or mode not in ("chat", "pt")
        or type(max_new_tokens) is not int
        or not 1 <= max_new_tokens <= config.context_length - len(prompt)
        or any(type(token) is not int or not 0 < token < config.vocab_size for token in prompt)
    ):
        return GenerationResult(generated_ids=(), reason="invalid_input")

    generated: list[int] = []
    blocked = [0, 1, 3, 4] if mode == "chat" else [0, 1, 3, 4, 5]
    rng = torch.Generator(device="cpu")
    if sampling is not None:
        rng.manual_seed(sampling.seed)
    training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            if cancelled is not None and cancelled():
                return GenerationResult(generated_ids=tuple(generated), reason="cancelled")
            prefix = prompt + tuple(generated)
            length = len(prefix)
            inputs = TokenInputs(
                input_ids=(prefix,),
                position_ids=(tuple(range(length)),),
                segment_ids=((0,) * length,),
                valid_mask=((True,) * length,),
            )
            logits = model(inputs)[0, -1].to(device="cpu", dtype=torch.float32, copy=True)
            if cancelled is not None and cancelled():
                return GenerationResult(generated_ids=tuple(generated), reason="cancelled")
            if logits.shape != (config.vocab_size,) or not torch.isfinite(logits).all():
                return GenerationResult(generated_ids=tuple(generated), reason="numerical_error")
            logits[blocked] = -torch.inf
            token = _select(logits, sampling, rng)
            if cancelled is not None and cancelled():
                return GenerationResult(generated_ids=tuple(generated), reason="cancelled")
            generated.append(token)
            if token in (2, 5):
                return GenerationResult(
                    generated_ids=tuple(generated), reason="end" if token == 5 else "eos"
                )
        return GenerationResult(generated_ids=tuple(generated), reason="length")
    finally:
        model.train(training)
