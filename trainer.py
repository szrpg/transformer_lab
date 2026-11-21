import torch
from torch import nn

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = .003
    ) -> None:
        self.model = model
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
        )

    def fit(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_steps: int = 301,
        log_every: int = 50,
    ) -> None:
        self.model.train()

        for step in range(num_steps):
            self.optimizer.zero_grad()

            logits, _ = self.model(inputs)

            loss = self.criterion(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )

            loss.backward()
            self.optimizer.step()

            if step % log_every == 0:
                print(f"Step {step}: Loss = {loss.item():.6f}")
