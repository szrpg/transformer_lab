from itertools import product

import torch


class CopyDataBuilder:
    def __init__(self):
        self.vocab = {
            "A": 0,
            "B": 1,
            "C": 2,
            "D": 3,
            "|": 4,
        }

    def build(self):
        train_sequences = []
        eval_sequences = []

        # 4種類のIDから、3文字の全組み合わせを作る
        for a, b, c in product(range(4), repeat=3):
            sequence = [
                a, b, c,
                self.vocab["|"],
                a, b, c,
            ]

            # 学習用と評価用に分けるための条件
            if c == (a + b) % 4:
                eval_sequences.append(sequence)
            else:
                train_sequences.append(sequence)

        return (
            self._make_batch(train_sequences),
            self._make_batch(eval_sequences),
        )

    def _make_batch(self, sequences):
        data = torch.tensor(sequences, dtype=torch.long)

        inputs = data[:, :-1]
        targets = data[:, 1:].clone()

        # コピーする3文字だけを採点する
        targets[:, :3] = -100

        return inputs, targets
