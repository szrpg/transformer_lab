from typing import Any

import torch
from torch import nn

from transformer_block import TransformerBlock


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 8,
        num_heads: int = 2,
        d_ff: int = 32,
        num_layers: int = 2,
        max_seq_len: int = 16,
    ) -> None:
        super().__init__()

        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )
        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

    def forward(self, token_ids: torch.Tensor):
        batch_size, seq_len = token_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence too long")

        positions = torch.arange(
            seq_len,
            device=token_ids.device,
        )

        x = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )

        attention_weights = []
        for block in self.blocks:
            x, weights = block(x)
            attention_weights.append(weights)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits, attention_weights
