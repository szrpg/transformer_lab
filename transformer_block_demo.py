import torch
from torch import nn

from transformer_block import TransformerBlock

torch.manual_seed(42)
device = torch.device("mps")

vocab = {"A": 0, "B": 1, "C": 2}
tokens = ["A", "B", "C"]

ids = torch.tensor(
    [vocab[t] for t in tokens],
    device=device,
)
positions = torch.arange(len(tokens), device=device)

token_embedding = nn.Embedding(3, 8).to(device)
position_embedding = nn.Embedding(16, 8).to(device)

x = token_embedding(ids) + position_embedding(positions)
x = x.unsqueeze(0)


block = TransformerBlock(
    d_model=8,
    num_heads=2,
    d_ff=32,
).to(device)

output, weights = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Weights shape:", weights.shape)

print("\nInput:")
print(x)

print("\nOutput:")
print(output)

print("\nOutput - Input:")
print(output - x)
