import pytest
import torch

from minigpt.models.generation import Sampling, generate_tokens


def scripted(tiny, rows):
    seen = []
    answers = iter(rows)

    def forward(inputs):
        assert not torch.is_grad_enabled() and not tiny.training
        seen.append(inputs.input_ids[0])
        weights = torch.full((*inputs.shape, tiny.config.vocab_size), -100.0)
        for token, weight in next(answers).items():
            weights[0, -1, token] = weight
        return weights

    tiny.forward = forward
    return seen


def test_controls_ties_and_recomputation(tiny):
    seen = scripted(tiny, [{0: 99, 1: 90, 3: 88, 4: 72, 17: 3, 7: 3}, {5: 3}])
    prompt = (1, 3, 8, 5, 4)
    result = generate_tokens(tiny, prompt, max_new_tokens=3)
    assert seen == [prompt, (*prompt, 7)]
    assert result.generated_ids == (7, 5) and result.reason == "end"
    assert tiny.training


def test_completion_masks_end(tiny):
    scripted(tiny, [{5: 10, 2: 7}])
    result = generate_tokens(tiny.eval(), (1,), max_new_tokens=1, mode="pt")
    assert result.generated_ids == (2,) and result.reason == "eos"
    assert not tiny.training


def test_sampled_prefix_tie_and_rng(tiny):
    rng = torch.get_rng_state()
    scripted(tiny, [{9: 1, 8: 1, 7: 1, 6: 1}] * 16)

    def sample(p):
        return generate_tokens(tiny, (1,), max_new_tokens=4, sampling=Sampling(seed=42, top_p=p))

    assert sample(0.25).generated_ids == (6,) * 4
    first = sample(0.5)
    assert first.reason == "length"
    assert set(first.generated_ids) <= {6, 7}
    assert first == sample(0.5)
    assert len(set(sample(1).generated_ids)) > 1
    assert torch.equal(rng, torch.get_rng_state())


def test_reserve_output_and_cancel(tiny):
    seen = scripted(tiny, [{8: 1}])
    for prompt, limit in [((), 1), ((1,), 32), ((1,), 0), ((1, 262), 2), ((1, 0), 2)]:
        assert generate_tokens(tiny, prompt, max_new_tokens=limit).reason == "invalid_input"
    assert not seen
    result = generate_tokens(tiny, (1,), max_new_tokens=31, cancelled=lambda: bool(seen))
    assert not result.generated_ids and result.reason == "cancelled"
    assert len(seen) == 1


def test_nonfinite_logits(tiny):
    scripted(tiny, [{6: 1}, {7: float("nan")}])
    result = generate_tokens(tiny, (1,), max_new_tokens=2)
    assert result.reason == "numerical_error" and result.generated_ids == (6,)


@pytest.mark.parametrize(
    "settings",
    [{"temperature": 0}, {"temperature": float("inf")}, {"top_p": 1.1}, {"top_p": 0}, {"seed": -1}],
)
def test_invalid_sampling(settings):
    with pytest.raises(ValueError):
        Sampling(**({"seed": 0} | settings))


def test_actual_model_generates(tiny):
    result = generate_tokens(tiny, (1, 12), mode="pt", max_new_tokens=2)
    assert result.reason in {"eos", "length"}
    assert 0 < len(result.generated_ids) <= 2
