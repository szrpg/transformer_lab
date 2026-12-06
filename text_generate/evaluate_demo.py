import torch

from gpt_model import GPTModel
from evaluator import Evaluator


device = torch.device("mps")

# 保存したデータを読み込む
checkpoint = torch.load(
    "gpt_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)

vocab = checkpoint["vocab"]
model_config = checkpoint["model_config"]

model = GPTModel(**model_config)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)

# 評価データ
tokens = ["A", "B", "C", "D"]
ids = [vocab[token] for token in tokens]

inputs = torch.tensor(
    [ids[:-1]], dtype=torch.long
)
targets = torch.tensor(
    [ids[1:]], dtype=torch.long
)

evaluator = Evaluator(model=model)

metrics = evaluator.evaluate(
    inputs=inputs,
    targets=targets
)

print(f"Loss: {metrics['loss']:.6f}")
print(f"Next-token accuracy: {metrics['accuracy']:.1%}")
