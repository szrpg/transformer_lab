import math
from typing import Any

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        d_k = k.shape[-1]
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(d_k)

        seq_len = x.shape[-2]

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        output = weights @ v

        return output, weights
