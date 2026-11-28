from character_tokenizer import CharacterTokenizer
from text_data_builder import TextDataBuilder


train_text = "ねこがすき。いぬもすき。"

tokenizer = CharacterTokenizer(train_text)
builder = TextDataBuilder(tokenizer)

inputs, targets = builder.build(train_text)

print("Inputs:", inputs)
print("Targets:", targets)
print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

print("Input text:", tokenizer.decode(inputs[0].tolist()))
print("Target text:", tokenizer.decode(targets[0].tolist()))
