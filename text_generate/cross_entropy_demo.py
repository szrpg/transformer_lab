import torch
from torch import nn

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

tokens = [
    "A",
    "B",
    "C",
    "D"
]
ids = [vocab[t] for t in tokens]

inputs = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
targets = torch.tensor([ids[1:]], dtype=torch.long, device=device)

model = GPTModel(
    vocab_size=len(vocab),
    d_model=8,
    num_heads=2,
    d_ff=32,
    num_layers=2,
    max_seq_len=16,
).to(device)

logits, _ = model(inputs)

criterion = nn.CrossEntropyLoss()

loss = criterion(
    logits.reshape(-1, len(vocab)),
    targets.reshape(-1),
)

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)
print("Loss:", loss.item())

probabilities = torch.softmax(logits, dim=-1)

for i, target_id in enumerate(targets[0]):
    target_id = int(target_id.item())
    p = probabilities[0, i, target_id].item()
    print(f"Position {i}: correct probability = {p:.4f}")
