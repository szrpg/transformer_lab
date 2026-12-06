import math

import torch
from torch import nn

from self_attention import SelfAttention


torch.manual_seed(2)
device = torch.device("mps")

# 入力：3トークン、8次元
vocab = {
    "A": 0,
    "B": 1,
    "C": 2
}
tokens = [
    "A",
    "B",
    "C"
]

ids = torch.tensor(
    [vocab[t] for t in tokens],
    device=device
)

positions = torch.arange(len(tokens), device=device)

token_embedding = nn.Embedding(3, 8).to(device)
position_embedding = nn.Embedding(16, 8).to(device)

x = token_embedding(ids) + position_embedding(positions)

# Self Attention
attention = SelfAttention(d_model=8).to(device)
output, weights = attention(x)

print("Input: ", x.shape, "\n", x)
print("Output: ", output.shape, "\n", output)
print("Attention weights: ", weights.shape, "\n", weights)
