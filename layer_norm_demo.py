import torch
from torch import nn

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
x = x.unsqueeze(0)

# LayerNorm
norm = nn.LayerNorm(8).to(device)
y = norm(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)

print("\nBefore:")
print(x)

print("\nAfter:")
print(y)

# 各トークンの平均・標準偏差
print("\nMean:", y.mean(dim=-1))
print("Std:", y.std(dim=-1, unbiased=False))

# 学習可能なパラメータ
print("\nGamma:", norm.weight)
print("Beta:", norm.bias)
