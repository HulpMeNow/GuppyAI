import torch
from dataset import train_data, val_data
from tokenizer import decode, encode


vocab_size = 65


#zip(current, next) # to iterate both simmultaneously'

def build_counts(data):
    counts = torch.zeros((vocab_size, vocab_size), dtype=torch.long)

    count_cur = data[:-1]
    count_nex = data[1:]

    for i, j in zip(count_cur, count_nex):
        counts[i, j] += 1

    return counts

def build_probabilities(counts):
    a = counts.float()  + 1.0
    probabilities = a / a.sum(dim=1, keepdim=True) #normalize
    return probabilities

#num tokens is how many new tokens to generate includ9ing starting  token
def generate(probabilities, start_token, num_tokens):
    tokens = [start_token]
    for _ in range(num_tokens):
        current_token = tokens[-1]
        p = probabilities[current_token]
        next_token = torch.multinomial(p, num_samples=1).item()
        tokens.append(next_token)
    return decode(tokens)

def evaluate(probabilities, data):
    current = data[:-1]
    following = data[1:]

    p = probabilities[current, following]

    return -torch.log(p).mean()

if __name__ == "__main__":

    counts = build_counts(train_data)
    probabilities = build_probabilities(counts)

    assert counts.shape == (vocab_size, vocab_size)
    assert counts.sum().item() == len(train_data) - 1

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(vocab_size)
    )

    assert torch.all(probabilities > 0)

    start_token = encode("H")[0]

    print(generate(probabilities, start_token, 500))

    train_loss = evaluate(probabilities, train_data)
    val_loss = evaluate(probabilities, val_data)

    print("Training loss:", train_loss.item())
    print("Validation loss:", val_loss.item())
    print("Perplexity:", torch.exp(val_loss).item())