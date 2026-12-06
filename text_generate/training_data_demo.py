import torch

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

print("ids[:-1]\n", ids[:-1])
print("ids[1:]\n", ids[1:])
inputs = torch.tensor([ids[:-1]], dtype=torch.long)
targets = torch.tensor([ids[1:]], dtype=torch.long)

print("Inputs:", inputs)
print("Targets:", targets)

print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)
