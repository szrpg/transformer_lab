import torch

from copy_data import CopyDataBuilder
from generator import Generator
from gpt_model import GPTModel


device = torch.device("mps")

checkpoint = torch.load(
    "copy_checkpoint.pt",
    map_location="cpu",
    weights_only=True,
)

vocab = checkpoint["vocab"]

model = GPTModel(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)

generator = Generator(model=model)

# 学習に使わなかった16件を用意
builder = CopyDataBuilder()
if builder.vocab != vocab:
    raise ValueError("モデルとデータの語彙が一致していません")

_, eval_batch = builder.build()
eval_inputs, eval_targets = eval_batch

id_to_token = {idx: token for token, idx in vocab.items()}


def decode(ids: list[int]) -> str:
    return " ".join(id_to_token[i] for i in ids)


correct = 0

for input_ids, target_ids in zip(eval_inputs, eval_targets):
    # 最初の3文字と区切りだけを渡す
    prompt_ids = input_ids[:4].tolist()

    # 正解は採点のために取り出す
    expected_ids = target_ids[target_ids != -100].tolist()

    # モデル自身の予測で3文字を生成
    generated_ids = generator.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=3,
    )

    # 返り値にはプロンプトも含まれるので、生成部分を取り出す
    predicted_ids = generated_ids[len(prompt_ids):]

    # 3文字すべて一致したか
    matched = predicted_ids == expected_ids
    correct += int(matched)

    print(
        f"{decode(prompt_ids)} -> {decode(predicted_ids)} "
        f"(正解: {decode(expected_ids)}) "
        f"{'OK' if matched else 'NG'}"
    )

total = len(eval_inputs)

print(
    f"\nExact match: {correct}/{total} "
    f"({correct / total:.1%})"
)


