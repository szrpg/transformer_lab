import torch

from copy_data import CopyDataBuilder
from evaluator import Evaluator
from gpt_model import GPTModel
from trainer import Trainer


torch.manual_seed(42)
device = torch.device("mps")

builder = CopyDataBuilder()
vocab = builder.vocab

train_barch, eval_batch = builder.build()

train_inputs, train_targets = train_barch
eval_inputs, eval_targets = eval_batch

model_config = {
    "vocab_size": len(vocab),
    "d_model": 8,
    "num_heads": 2,
    "d_ff": 32,
    "num_layers": 2,
    "max_seq_len": 16,
}
model = GPTModel(**model_config).to(device)

trainer = Trainer(
    model=model,
    learning_rate=.003,
)

trainer.fit(
    inputs=train_inputs.to(device),
    targets=train_targets.to(device),
    num_steps=301,
    log_every=50,
)

evaluator = Evaluator(model=model)

for name, inputs, targets in [
    ("Train", train_inputs, train_targets),
    ("Evaluation", eval_inputs, eval_targets)
]:
    metrics = evaluator.evaluate(
        inputs=inputs,
        targets=targets,
    )

    print(
        f"{name}: "
        f"Loss = {metrics['loss']:.6f}, "
        f"Accuracy = {metrics['accuracy']:.1%}"
    )

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "vocab": vocab,
    },
    "copy_checkpoint.pt",
)
print("Saved: copy_checkpoint.pt")