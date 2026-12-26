import torch

image = torch.tensor([
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 1, 0]
], dtype=torch.long)

tokens = image.flatten()

print(tokens[:8].tolist())  # 上半分：[0, 1, 1, 0, 1, 0, 0, 1]
print(tokens[8:].tolist())  # 下半分：[1, 0, 0, 1, 0, 1, 1, 0]
