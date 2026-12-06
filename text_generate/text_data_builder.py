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

    def build_batch(
        self,
        texts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not texts:
            raise ValueError("文章を1件以上指定してください。")

        batches = [self.build(text) for text in texts]
        lengths = {inputs.shape[1] for inputs, _ in batches}
        if len(lengths) != 1:
            raise ValueError("今回はすべて同じ文字数にそろえてください。")

        batch_inputs = torch.cat(
            [inputs for inputs, _ in batches],
            dim=0,
        )
        batch_targets = torch.cat(
            [targets for _, targets in batches],
            dim=0,
        )

        return batch_inputs, batch_targets