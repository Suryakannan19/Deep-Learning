import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

#PyTorch workflow:
# forward pass -> calculate loss -> optmizer zero grad -> Loss backward -> Optmizer step

# 1 download training data
train_data = datasets.MNIST(
    root = 'data',
    train = True,
    download = True,
    transform = ToTensor()
    )

#2 download testing data
test_data = datasets.MNIST(
    root = "data",
    train = False,
    download = True,
    transform = ToTensor()
)

#3 load data in small batches
train_loader = DataLoader(train_data,batch_size=32,shuffle = True)
test_loader = DataLoader(test_data, batch_size = 32, shuffle = False)

# 4 Create a model
class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(in_features = 28*28, out_features = 128),
            nn.ReLU(),
            nn.Linear(in_features = 128, out_features = 10 )
            )
        
    def forward(self,x):
        x = self.flatten(x)
        x = self.network(x)
        return x
model = DigitModel()

# 5. Loss func and Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params = model.parameters(), lr = 0.001)

#6 Train the model
epochs = 5

for epoch in range(epochs):
    print(f"Epoch {epoch + 1}")
    for images, labels in train_loader:
        y_pred = model(images)

        loss = loss_fn(y_pred, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Loss : {loss:.4f}")

# 7. Test the model
image, label = test_data[0]

model.eval()
with torch.inference_mode():
    y_pred = model(image.unsqueeze(dim=0))
    predicted_digit = y_pred.argmax(1).item()

print(f"Predicted digit: {predicted_digit}")
print(f"True label: {label}")

