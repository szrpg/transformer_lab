import torch

from gpt_model import GPTModel
from trainer import Trainer
from generator import Generator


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

trainer = Trainer(
    model=model,
    learning_rate=.003,
)

trainer.fit(
    inputs=inputs,
    targets=targets,
    num_steps=301,
    log_every=50,
)

generator = Generator(model=model)

generated = generator.generate(
    prompt_ids=[vocab["A"]],
    max_new_tokens=3,
)

id_to_token = {idx: token for token, idx in vocab.items()}

print(
    "\nGenerated:",
    " ".join(id_to_token[i] for i in generated),
)