import torch
from torch import nn


device = torch.device("mps")

vocab = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3
}

embedding_dim=8
max_seq_len = 16

token_embedding = nn.Embedding(
    num_embeddings=len(vocab),
    embedding_dim=embedding_dim,
).to(device)

position_embedding = nn.Embedding(
    num_embeddings=max_seq_len,
    embedding_dim=embedding_dim
).to(device)

tokens = ["A", "B", "A"]
ids = torch.tensor(
    [vocab[t] for t in tokens],
    device=device
)

# 位置ID: [0, 1, 2]
positions = torch.arange(len(tokens), device=device)

token_vectors = token_embedding(ids)
position_vectors = position_embedding(positions)

# トークンと位置のベクトルを加算
x = token_vectors + position_vectors

print("Token Embedding:")
print(token_vectors)

print("\nPositional Embedding:")
print(position_vectors)

print("\nCombined:")
print(x)

print("\nshape:", x.shape)


print("\n同じAでも位置が違うと表現が変わる")
print("A at position 0:", x[0])
print("A at position 2:", x[2])
