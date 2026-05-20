import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

train_data = datasets.MNIST(
    root = 'data',
    train = True,
    download = True,
    transform = ToTensor()
)

test_data = datasets.MNIST(
    root = "data",
    train = False,
    download = True,
    transform = ToTensor()
)
train_loader = DataLoader(train_data,batch_size=32,shuffle = True)
test_loader = DataLoader(test_data, batch_size = 32, shuffle = False)

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels = 1, out_channels = 16, kernel_size = 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features = 32*5*5, out_features = 128),
            nn.ReLU(),
            nn.Linear(in_features = 128, out_features = 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x
    
model = DigitCNN()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params = model.parameters(), lr = 0.001)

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


image, label = test_data[0]

model.eval()
with torch.inference_mode():
    y_pred = model(image.unsqueeze(dim=0))
    predicted_digit = y_pred.argmax(1).item()

print(f"Predicted digit: {predicted_digit}")
print(f"True label: {label}")