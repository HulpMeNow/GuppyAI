import torch
#z = torch.tensor([1.0, 2.0, 3.0, 4.0])
z = torch.tensor([1001.0, 1002.0, 1003.0, 1004.0])
target = 2


def softmax(z):
    #return torch.exp(z) / torch.sum(torch.exp(z))
    # wont be stable for large z values ( the above part)
    m = torch.max(z)
    return torch.exp(z - m) / torch.sum(torch.exp(z - m)) #stable

def cross_entropy(z,target):
    m = torch.max(z)
    return torch.log(torch.sum(torch.exp(z - m))) - (z[target] - m)

print(softmax(z))
print(cross_entropy(z, target))