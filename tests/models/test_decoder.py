import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from minigpt.contracts.identity import CompatibilityError
from minigpt.contracts.inputs import TokenInputs
from minigpt.models.config import resolve_model_config
from minigpt.models.gpt import CausalAttention, attention_mask
from minigpt.models.registry import build_model


def one(tokens):
    return TokenInputs(
        input_ids=(tokens,),
        position_ids=(tuple(range(len(tokens))),),
        segment_ids=((0,) * len(tokens),),
        valid_mask=((True,) * len(tokens),),
    )


def test_independent_rng_and_initialization(tiny):
    rng = torch.get_rng_state()
    replica = build_model(tiny.config)
    other = build_model(tiny.config, seed=7)
    assert torch.equal(rng, torch.get_rng_state())
    for name, p in tiny.named_parameters():
        assert torch.equal(p, replica.get_parameter(name))
        if name.endswith("bias"):
            assert not p.count_nonzero()
        elif p.ndim == 1:
            assert torch.all(p == 1)
        else:
            assert not torch.equal(p, other.get_parameter(name))
            std = (
                0.02 / math.sqrt(2 * tiny.config.layers)
                if name.endswith(("attention.out.weight", "ffn.down.weight"))
                else 0.02
            )
            assert p.detach().std().item() == pytest.approx(std, rel=0.07)


def test_tied_logits_and_finite_gradients(tiny):
    inputs = one((1, 28, 31))
    logits = tiny(inputs)
    assert tiny.output_weight is tiny.token_embedding.weight
    assert tiny.config.parameter_count == 118048
    x = tiny.token_embedding(torch.tensor(inputs.input_ids)) + tiny.position_embedding(
        torch.tensor(inputs.position_ids)
    )
    for block in tiny.blocks:
        x = x + block.attention(block.norm1(x), None)
        x = x + block.ffn(block.norm2(x))
    torch.testing.assert_close(logits, tiny.final_norm(x) @ tiny.token_embedding.weight.T)
    F.cross_entropy(logits[0], torch.tensor([28, 31, 2])).backward()
    for p in tiny.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert tiny.output_weight.grad[100].count_nonzero()  # output path, absent from input


def test_attention_reference_and_head_order():
    root = Path(__file__).resolve().parents[2] / "configs/models"
    cfg = resolve_model_config(root / "base.json", root / "a.json")
    attention = CausalAttention(cfg)
    x = torch.linspace(-1, 1, 3 * cfg.width).view(1, 3, cfg.width)
    q, k, v = [
        F.linear(x, weight, bias)
        for weight, bias in zip(
            attention.qkv.weight.chunk(3), attention.qkv.bias.chunk(3), strict=True
        )
    ]
    heads = []
    for i in range(cfg.heads):
        s = slice(64 * i, 64 * (i + 1))
        scores = q[..., s] @ k[..., s].transpose(-2, -1) / 8
        scores = scores.masked_fill(torch.ones(3, 3, dtype=torch.bool).triu(1), -torch.inf)
        heads.append(scores.softmax(-1) @ v[..., s])
    torch.testing.assert_close(attention(x, None), attention.out(torch.cat(heads, dim=-1)))


def test_swiglu_fused_reference_and_gradient(tiny):
    ffn = tiny.blocks[0].ffn
    x = torch.linspace(-1, 1, 128).reshape(2, -1).requires_grad_()
    w = torch.cat([ffn.gate.weight, ffn.up.weight])
    b = torch.cat([ffn.gate.bias, ffn.up.bias])
    gate, up = F.linear(x, w, b).chunk(2, dim=-1)
    expected = ffn.down(gate * gate.sigmoid() * up)
    actual = ffn(x)
    torch.testing.assert_close(actual, expected)
    params = (x, *ffn.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params)
    )


@pytest.mark.parametrize("branch", ["gate", "up"])
def test_each_swiglu_branch_contributes(tiny, branch):
    ffn = tiny.blocks[0].ffn
    with torch.no_grad():
        layer = getattr(ffn, branch)
        layer.weight.zero_()
        layer.bias.zero_()
        assert not ffn(torch.ones(64)).count_nonzero()


def test_mask_polarity_and_padding():
    segments = torch.tensor([[0, 0, 1, -1, -1]])
    expected = torch.eye(5, dtype=torch.bool)
    expected[1, 0] = True
    assert torch.equal(attention_mask(segments), expected[None, None])


def test_segment_and_future_isolation(tiny):
    packed = TokenInputs(
        input_ids=((1, 99, 1, 60, 77, 0), (12, 0, 0, 0, 0, 0)),
        segment_ids=((0, 0, 1, 1, 1, -1), (0, -1, -1, -1, -1, -1)),
        position_ids=((0, 1, 0, 1, 2, 0), (0, 0, 0, 0, 0, 0)),
        valid_mask=((True,) * 5 + (False,), (True,) + (False,) * 5),
    )
    logits = tiny(packed)
    assert torch.isfinite(logits).all()
    assert not logits[~torch.tensor(packed.valid_mask)].count_nonzero()
    torch.testing.assert_close(logits[0, 2:5], tiny(one((1, 60, 77)))[0])
    torch.testing.assert_close(logits[1, 0], tiny(one((12,)))[0, 0])
    torch.testing.assert_close(logits[0, 2:4], tiny(one((1, 60, 88)))[0, :2])
    logits[0, 3].sum().backward()
    # Only the first two positions in the second segment participate in this query.
    assert not tiny.position_embedding.weight.grad[2:].count_nonzero()


def test_context_and_vocabulary_limits(tiny):
    assert tiny(one((261,) * 32)).shape == (1, 32, 262)
    for tokens in [(1,) * 33, (262,)]:
        with pytest.raises(CompatibilityError):
            tiny(one(tokens))
    with pytest.raises(ValueError):
        one(())
