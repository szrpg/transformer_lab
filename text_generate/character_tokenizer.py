class CharacterTokenizer:
    def __init__(self, text: str) -> None:
        if not text:
            raise ValueError("語彙を作るためのテキストが必要です。")

        # 重複を除く
        characters = sorted(set(text))

        # 文字 → ID
        self.vocab = {
            character: token_id
            for token_id, character in enumerate(characters)
        }

        # ID → 文字
        self.id_to_token = {
            token_id: character
            for character, token_id in self.vocab.items()
        }

        self.vocab_size = len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.vocab[character] for character in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self.id_to_token[token_id]
            for token_id in token_ids
        )