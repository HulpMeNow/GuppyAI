import torch
from tokenizer import encode, decode, text

data = torch.tensor(encode(text), dtype=torch.long)

train_data = data[:int(0.9*len(data))]

val_data = data[int(0.9*len(data)):]

block_size = 8 # how many preceding chars we consider
batch_size  = 4

device =  "cuda" if torch.cuda.is_available() else "cpu"
# shoud default to gpu for tensors.

def get_batch(split):
    source = train_data if split == 'train' else val_data

    indices = torch.randint(0,len(source)-block_size, (batch_size,))

    input_window = [source[i:i+block_size] for i in indices]
    target_window = [source[i+1:i+block_size+1] for i in indices]

    x = torch.stack(input_window)
    y = torch.stack(target_window)
    x= x.to(device)
    y= y.to(device)
    return x,y

if __name__ == "__main__":

    x, y = get_batch("train")

    print("Input:")
    print(x)

    print("Target:")
    print(y)

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Data type:", x.dtype)
    print("Device:", x.device)

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])

    print("\nDecoded batches:")

    for i in range(batch_size):
        print("Input: ", repr(decode(x[i].tolist())))
        print("Target:", repr(decode(y[i].tolist())))
        print()

    print("All tests passed.")