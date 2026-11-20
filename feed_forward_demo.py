import torch
from torch import nn

from feed_forward import FeedForward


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

ffn = FeedForward(d_model=8, d_ff=32).to(device)
output = ffn(x)

print("Input:", x.shape)
print("Output:", output.shape)

print("\nBefore:")
print(x)

print("\nAfter:")
print(output)
