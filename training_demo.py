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

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=.003
)

model.train()

for step in range(301):
    optimizer.zero_grad()

    logits, _ = model(inputs)

    loss = criterion(
        logits.reshape(-1, len(vocab)),
        targets.reshape(-1),
    )

    loss.backward()

    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}: Loss = {loss.item():.6f}")
