import math
from typing import Any

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, d_model = x.shape

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        def split_heads(t):
            t = t.reshape(
                batch_size,
                seq_len,
                self.num_heads,
                self.head_dim
            )
            return t.transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        output = weights @ v

        output = output.transpose(1, 2)
        output = output.reshape(batch_size, seq_len, d_model)

        output = self.w_o(output)

        return output, weights
