import torch
from torch import nn
import matplotlib.pyplot as plt

weight = 0.7
bias = 0.3
X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)
y = weight*X + bias
print(X[:10], y[:10])
print(len(X), len(y))

train_split = int(0.8*len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

plt.scatter(X_train, y_train, c="b", label="Training data")
plt.scatter(X_test, y_test, c="r", label="Testing data")
plt.legend()
plt.show()