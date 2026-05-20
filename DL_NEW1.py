import torch
import numpy as np

# a = torch.ones(5)
# a.add_(1)
# print(a)
# b = a.numpy()
# print(b)

torch.manual_seed(42)
Tensor_A = torch.rand(3,4)

torch.manual_seed(42)
Tensor_B = torch.rand(3,4)
print(Tensor_A == Tensor_B,Tensor_A.device,Tensor_B.device)