from typing import Any

import torch
from torch import nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
    ) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor):
        attention_output, weihgts = self.attention(
            self.norm1(x)
        )
        x = x + attention_output

        x = x + self.ffn(self.norm2(x))

        return x, weihgts
