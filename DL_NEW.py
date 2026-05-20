import torch
# x = torch.rand(2,2)
# y = torch.rand(2,2)
# z = torch.add(x,y)
# z = torch.sub(x,y)
# z = torch.mul(x,y)
# z = torch.div(x,y)
# print(z)
# x = torch.zeros(2,2)
# x = torch.ones(2,2)
# print(x.dtype)
# print(x)

# x = torch.arange(1,20,2)
# print(x.ndim)
# print(x)

# y = torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
# print(y.ndim)
# print(y)

# z = torch.tensor([[[1,2,3],[4,5,6],[7,8,9]]])
# print(z.ndim)
# print(z)

tensor_A = torch.tensor([[1,2],
                         [3,4],
                         [5,6]])
tensor_B = torch.tensor([[7,10],
                        [8,11],
                        [9,12]])

result = torch.matmul(tensor_A,tensor_B.T) # Transpose tensor_B to match the shape for matrix multiplication
print(result)