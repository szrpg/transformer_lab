import torch

from gpt_model import GPTModel


torch.manual_seed(42)
device = torch.device("mps")

# 自作の語彙
vocab = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
}

# 入力
tokens = ["A", "B", "C"]

ids = torch.tensor(
    [[vocab[t] for t in tokens]],
    dtype=torch.long,
    device=device,
)


# GPT型モデル
model = GPTModel(
    vocab_size=len(vocab),
    d_model=8,
    num_heads=2,
    d_ff=32,
    num_layers=2,
    max_seq_len=16,
).to(device)

# 順伝播
logits, attention_weights = model(ids)

print("Input:", ids.shape)
print("Logits:", logits.shape)

for i, weights in enumerate(attention_weights):
    print(f"Block {i} Attention:", weights.shape)


# 最後のトークン位置での予測
last_logits = logits[0, -1]

# 確率へ変換
probabilities = torch.softmax(last_logits, dim=-1)

print("\nNext token probabilities:")

for token, idx in vocab.items():
    print(f"{token}: {probabilities[idx].item():.4f}")

# 最も確率の高いトークン
next_id = torch.argmax(probabilities).item()
id_to_token = {idx: token for token, idx in vocab.items()}

print("\nPredicted:", id_to_token[next_id])

