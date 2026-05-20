import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

train_data = datasets.CIFAR10(
    root = 'data',
    train = True,
    download = True,
    transform = ToTensor()
)

test_data = datasets.CIFAR10(
    root = "data",
    train = False,
    download = True,
    transform = ToTensor()
)

train_loader = DataLoader(train_data,batch_size=64,shuffle = True)
test_loader = DataLoader(test_data, batch_size = 64, shuffle = False)

class CIFAR_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels = 3, out_channels = 32, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features = 128*4*4, out_features = 256),
            nn.ReLU(),
            nn.Linear(in_features = 256, out_features = 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x
    
model = CIFAR_CNN()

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
    print(f"Loss : {loss.item()}")



import matplotlib.pyplot as plt

classes = [
    "airplane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

image, label = test_data[0]

model.eval()

with torch.inference_mode():
    y_pred = model(image.unsqueeze(0))
    predicted_class = y_pred.argmax(1).item()

# Convert image shape from [C,H,W] -> [H,W,C]
image_display = image.permute(1, 2, 0)

plt.imshow(image_display)

plt.title(
    f"Predicted: {classes[predicted_class]}\nActual: {classes[label]}"
)

plt.axis("off")

plt.show()