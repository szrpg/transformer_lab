from character_tokenizer import CharacterTokenizer


train_text = "ねこがすき。いぬもすき。"

tokenizer = CharacterTokenizer(train_text)

token_ids = tokenizer.encode(train_text)
decoded_text = tokenizer.decode(token_ids)

print("Vocab:", tokenizer.vocab)
print("Vocab size:", tokenizer.vocab_size)
print("Original:", train_text)
print("Token IDs:", token_ids)
print("Decoded:", decoded_text)
print("Match:", decoded_text == train_text)
