import torch
from torch import nn

from multi_head_attention import MultiHeadAttention


torch.manual_seed(42)
device = torch.device("mps")

vocab = {
    "A": 0,
    "B": 1,
    "C": 2,
}
tokens = [
    "A",
    "B",
    "C",
]

ids = torch.tensor(
    [vocab[t] for t in tokens],
    device=device
)

positions = torch.arange(len(tokens), device=device)

token_embedding = nn.Embedding(3, 8).to(device)
position_embedding = nn.Embedding(16, 8).to(device)

x = token_embedding(ids) + position_embedding(positions)
# バッチ次元を追加
x = x.unsqueeze(0)

attention = MultiHeadAttention(
    d_model=8,
    num_heads=2,
).to(device)

output, weights = attention(x)

print("Input:", x.shape)
print("Output:", output.shape)
print("Weights:", weights.shape)

print("\nHead 0:")
print(weights[0, 0])

print("\nHead 1:")
print(weights[0, 1])
