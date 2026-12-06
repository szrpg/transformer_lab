import torch
from torch import nn


class Evaluator:
    def __init__(
        self,
        model: nn.Module
    ) -> None:
        self.model = model
        self.criterion = nn.CrossEntropyLoss()

    def evaluate(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, float]:
        self.model.eval()

        device = next(self.model.parameters()).device
        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            logits, _ = self.model(inputs)

            loss = self.criterion(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )

            predictions = logits.argmax(dim=-1)

            # 採点する位置を取得
            valid = targets != -100

            accuracy = (predictions[valid] == targets[valid]).float().mean()

        return {
            "loss": float(loss.item()),
            "accuracy": float(accuracy.item()),
        }