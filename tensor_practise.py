import torch

A = torch.tensor(
    [[1, 2, 3], [4, 5, 6]],
    dtype=torch.float32
)
A =  A.to("cuda")

B = torch.tensor(
    [[1, 2], [3, 4], [5, 6]],
    dtype=torch.float32,
    device="cuda"
)   

print(A.dtype)
print(B.dtype)

print(A @ B)
print(A.T @ A)

print(torch.linalg.matrix_norm(A, ord="fro"))