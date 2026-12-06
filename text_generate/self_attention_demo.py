import math

import torch
from torch import nn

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

w_q = nn.Linear(8, 8, bias=False).to(device)
w_k = nn.Linear(8, 8, bias=False).to(device)
w_v = nn.Linear(8, 8, bias=False).to(device)

q = w_q(x)
k = w_k(x)
v = w_v(x)

print("X:", x.shape)
print("X:", x)
print("Q:", q.shape)
print("Q:", q)
print("K:", k.shape)
print("K:", k)
print("V:", v.shape)
print("V:", v)


# Attention Score
# \[ S=\frac{QK^T}{\sqrt{d_k}} \]

d_k = k.shape[-1]

raw_scores = q @ k.transpose(-2, -1)

scores = raw_scores / math.sqrt(d_k)

print("\n")
print("Raw Attention Scores:")
print(raw_scores)
print("\n")
print("Scaled Attention Scores:")
print(scores)
print("\n")
print("shape: ", scores.shape)


# Causal Mask と Softmax

# トークン数
seq_len = scores.shape[-1]

# 未来のトークンをTrueに
mask = torch.triu(
    torch.ones(
        seq_len,
        seq_len,
        dtype=torch.bool,
        device=device
    ),
    diagonal=1
)

# 未来のスコアを-infに
masked_scores = scores.masked_fill(mask, float("-inf"))

# 行ごとにSoftmaxを適用
attention_weights = torch.softmax(masked_scores, dim=-1)


print("\nCausal Mask:")
print(mask)

print("\nMasked Scores:")
print(masked_scores)

print("\nAttention Weights:")
print(attention_weights)

print("\nRow sums:")
print(attention_weights.sum(dim=-1))


# Attention の出力を計算
output = attention_weights @ v

print("\nValue:")
print(v)

print("\nAttention Output:")
print(output)

print("\nShape:", output.shape)



def attend(q, k, v):
    scores = q @ k.T / (k.shape[-1] ** 0.5)
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights, weights @ v

with torch.no_grad():
    # QのCだけを変更
    q2 = q.clone()
    q2[2] *= 2

    # KのBを変更
    k2 = k.clone()
    k2[1] *= 2

    # VのBを変更
    v2 = v.clone()
    v2[1] += 1

    original_w, original_o = attend(q, k, v)
    q_w, q_o = attend(q2, k, v)
    k_w, k_o = attend(q, k2, v)
    v_w, v_o = attend(q, k, v2)

    print("\nOriginal Weights:\n", original_w)
    print("\nQ changed:\n", q_w)
    print("\nK changed:\n", k_w)
    print("\nV changed:\n", v_w)

    print("\nOriginal C output:\n", original_o[2])
    print("\nV changed C output:\n", v_o[2])


# QとKがなぜ別のLinearを使うのか
with torch.no_grad():
    print("\n")
    print("QとKがなぜ別のLinearを使うのか")
    q = w_q(x)
    k = w_k(x)

    raw_scores = q @ k.T
    print(raw_scores)
    print(torch.allclose(raw_scores, raw_scores.T))

    q = w_q(x)
    k = w_q(x)

    raw_scores = q @ k.T
    print(raw_scores)
    print(torch.allclose(raw_scores, raw_scores.T))

