import torch

from gpt_model import GPTModel
from generator import Generator


device = torch.device("mps")

# 保存したデータを読み込む
checkpoint = torch.load(
    "gpt_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)

vocab = checkpoint["vocab"]
model_config = checkpoint["model_config"]

# 同じ構造のモデルを作り、学習済みの重みを入れる
model = GPTModel(**model_config)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)

# 読み込んだモデルで生成する
generator = Generator(model=model)

generated = generator.generate(
    prompt_ids=[vocab["A"]],
    max_new_tokens=3,
)

id_to_token = {idx: token for token, idx in vocab.items()}

print(
    "Generated:",
    " ".join(id_to_token[i] for i in generated),
)