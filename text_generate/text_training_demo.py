import torch

from character_tokenizer import CharacterTokenizer
from text_data_builder import TextDataBuilder
from gpt_model import GPTModel
from trainer import Trainer
from generator import Generator


torch.manual_seed(42)
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

train_text = "ねこがすき。いぬもすき。"

tokenizer = CharacterTokenizer(train_text)
builder = TextDataBuilder(tokenizer)

inputs, targets = builder.build(train_text)
inputs = inputs.to(device)
targets = targets.to(device)

model = GPTModel(
    vocab_size=tokenizer.vocab_size,
    d_model=8,
    num_heads=2,
    d_ff=32,
    num_layers=2,
    max_seq_len=16,
).to(device)

trainer = Trainer(model, learning_rate=.003)
trainer.fit(inputs, targets, num_steps=501, log_every=100)

generator = Generator(model)

prompt = "ね"
prompt_ids = tokenizer.encode(prompt)

total_tokens = len(tokenizer.encode(train_text))
max_new_tokens = total_tokens - len(prompt_ids)

generated_ids = generator.generate(
    prompt_ids=prompt_ids,
    max_new_tokens=max_new_tokens,
)

generated_text = tokenizer.decode(generated_ids)

print("\nPrompt:", prompt)
print("Generated:", generated_text)
print("Match:", generated_text == train_text)
