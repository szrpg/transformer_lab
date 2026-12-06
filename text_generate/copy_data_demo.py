from copy_data import CopyDataBuilder


builder = CopyDataBuilder()

train_batch, eval_batch = builder.build()

train_inputs, train_targets = train_batch
eval_inputs, eval_targets = eval_batch

print("Vocab:", builder.vocab)

print("Train:", train_inputs.shape, train_targets.shape)
print("Evaluation:", eval_inputs.shape, eval_targets.shape)

print("\nInput example:", train_inputs[0])
print("Target example:", train_targets[0])
