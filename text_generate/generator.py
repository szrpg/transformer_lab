import torch
from torch import nn


class Generator:
    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 3,
    ) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_idsには1つ以上のIDが必要です")

        self.model.eval()

        device = next(self.model.parameters()).device

        generated = prompt_ids.copy()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                input_ids = torch.tensor(
                    [generated],
                    dtype=torch.long,
                    device=device,
                )

                logits, _ = self.model(input_ids)
                next_logits = logits[0, -1, :]

                next_id = int(torch.argmax(next_logits).item())
                generated.append(next_id)

        return generated
