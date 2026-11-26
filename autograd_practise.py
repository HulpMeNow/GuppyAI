import torch


x = torch.tensor(
    [[1], [2], [3]],
    dtype=torch.float32,
    device="cuda"
) 
w = torch.tensor(
    [[2], [1], [-1]],
    dtype=torch.float32,
    device="cuda",
    requires_grad=True
) 
y =  3
y_pred = w.T @ x

loss = (y_pred - y) ** 2
loss.backward() 
#print(w.grad)
eta = 0.05
with torch.no_grad():
    w -= eta * w.grad

y_pred = w.T @ x
loss = (y_pred - y) ** 2
print("new param", w)
print("new loss:", loss)
print("new prediction:", y_pred)