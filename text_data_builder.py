import torch

from character_tokenizer import CharacterTokenizer


class TextDataBuilder:
    def __init__(self, tokenizer: CharacterTokenizer) -> None:
        self.tokenizer = tokenizer

    def build(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer.encode(text)

        if len(token_ids) < 2:
            raise ValueError("学習用の文章には2文字以上必要です。")

        data = torch.tensor(token_ids, dtype=torch.long)
        data = data.unsqueeze(0)

        inputs = data[:, :-1]

        targets = data[:, 1:].clone()

        return inputs, targets
