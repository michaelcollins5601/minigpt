"""Uncached decoder. Use registry.build_model or registry.load_model to create one."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from minigpt.contracts.inputs import TokenInputs

from .config import ModelConfig


def attention_mask(segments: Tensor) -> Tensor:
    """SDPA True allows a key. Invalid queries attend only to themselves."""
    same_segment = segments.unsqueeze(2) == segments.unsqueeze(1)
    allowed = (same_segment & (segments.unsqueeze(1) >= 0)).tril()
    allowed.diagonal(dim1=1, dim2=2).fill_(True)
    return allowed.unsqueeze(1)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.out = nn.Linear(config.width, config.width)

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        batch, length, width = x.shape
        fused = self.qkv(x).reshape(batch, length, 3, self.heads, 64)
        q, k, v = fused.permute(2, 0, 3, 1, 4).unbind(0)
        heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        result: Tensor = self.out(heads.transpose(1, 2).reshape(batch, length, width))
        return result


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d, m = config.width, config.ffn_width
        self.gate = nn.Linear(d, m) if config.ffn == "swiglu" else None
        self.up = nn.Linear(d, m)
        self.down = nn.Linear(m, d)

    def forward(self, x: Tensor) -> Tensor:
        up = self.up(x)
        hidden = F.gelu(up) if self.gate is None else F.silu(self.gate(x)) * up
        result: Tensor = self.down(hidden)
        return result


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = CausalAttention(config)
        self.norm2 = nn.LayerNorm(config.width)
        self.ffn = FeedForward(config)

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        residual = x + self.attention(self.norm1(x), mask)
        output: Tensor = residual + self.ffn(self.norm2(residual))
        return output


class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.width)

    @property
    def output_weight(self) -> Tensor:
        """The output projection always reads the live embedding, including after reload."""
        return self.token_embedding.weight

    def forward(self, inputs: TokenInputs) -> Tensor:
        inputs.check_limits(self.config.vocab_size, self.config.context_length)
        device = self.output_weight.device
        ids = torch.tensor(inputs.input_ids, dtype=torch.long, device=device)
        positions = torch.tensor(inputs.position_ids, dtype=torch.long, device=device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        # In a validated row, a final segment of zero means one unpadded example.
        mask = padding = None
        if any(row[-1] != 0 for row in inputs.segment_ids):
            segments = torch.tensor(inputs.segment_ids, dtype=torch.long, device=device)
            mask = attention_mask(segments)
            padding = (segments < 0).unsqueeze(-1)
        for block in self.blocks:
            x = block(x, mask)
            if padding is not None:
                x = x.masked_fill(padding, 0.0)
        x = self.final_norm(x)
        if padding is not None:
            x = x.masked_fill(padding, 0.0)
        return F.linear(x, self.output_weight)
