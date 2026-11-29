import torch

from gpt_model import GPTModel
from trainer import Trainer
from evaluator import Evaluator
from generator import Generator
from character_tokenizer import CharacterTokenizer
from text_data_builder import TextDataBuilder


train_texts = [
    "あかでねこはとまる。",
    "あおでねこはすすむ。",
    "あかでいぬはとまる。",
    "あおでいぬはすすむ。",
    "あかでとりはとまる。",
    "あおでうまはすすむ。",
]

eval_texts = [
    # "あおでとりはすすむ。",
    # "あかでうまはとまる。",
    "あおでとりはすす",
    "あおでとりはすと",
]

tokenizer = CharacterTokenizer("".join(train_texts))
builder = TextDataBuilder(tokenizer)

train_inputs, train_targets = builder.build_batch(train_texts)
eval_inputs, eval_targets = builder.build_batch(eval_texts)

print("Vocab size:", tokenizer.vocab_size)
print("Train:", train_inputs.shape, train_targets.shape)
print("Evaluation:", eval_inputs.shape, eval_targets.shape)

print(
    "Evaluation input:",
    tokenizer.decode(eval_inputs[0].tolist()),
)
print(
    "Evaluation target:",
    tokenizer.decode(eval_targets[0].tolist()),
)


torch.manual_seed(42)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = GPTModel(
    vocab_size=tokenizer.vocab_size,
    d_model=8,
    num_heads=1,
    # num_heads=2,
    d_ff=32,
    num_layers=2,
    max_seq_len=16,
).to(device)

trainer = Trainer(model, learning_rate=.003)
trainer.fit(
    train_inputs.to(device),
    train_targets.to(device),
    num_steps=41,
    # num_steps=501,
    log_every=10,
    # log_every=100,
)

evaluator = Evaluator(model)
for name, inputs, targets in [
    ("Train", train_inputs, train_targets),
    ("Evaluation", eval_inputs, eval_targets)
]:
    result = evaluator.evaluate(inputs, targets)
    print(f"{name}: Loss = {result['loss']:.4f}, Accuracy = {result['accuracy']:.1%}")

generator = Generator(model)

for animal in ["とり", "うま"]:
    for color, expected in [("あか", "とまる。"), ("あお", "すすむ。")]:
        prompt = f"{color}で{animal}は"
        prompt_ids = tokenizer.encode(prompt)

        generated_ids = generator.generate(prompt_ids, max_new_tokens=4)
        continuation = tokenizer.decode(generated_ids[len(prompt_ids):])

        kind = "学習済み" if prompt + expected in train_texts else "未見"
        print(f"[{kind}] {prompt} → {continuation}（期待: {expected}）")