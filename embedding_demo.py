import torch
from torch import nn


device = torch.device("mps")

vocab = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3
}

# トークンを8次元ベクトルへ
embedding = nn.Embedding(
    num_embeddings=4,
    embedding_dim=8
).to(device)

# 入力系列
tokens = ["A", "B", "C"]
ids = torch.tensor(
    [vocab[t] for t in tokens],
    device=device
)

# ベクトルへ変換
vectors = embedding(ids)

print(embedding)
print(embedding.weight)
print(tokens)
print(ids)
print(vectors)
print("shape:", vectors.shape)
