# ============================================================
#  DEEP LEARNING - IMAGE CLASSIFICATION (Beginner Friendly)
#  Dataset : MNIST (handwritten digits 0-9)
#  Framework: PyTorch
# ============================================================
#
#  INSTALL DEPENDENCIES first (run in your terminal):
#    pip install torch torchvision matplotlib
#
# ============================================================


# --- STEP 1: Import the tools we need ---
import torch                              # Main deep learning library
import torch.nn as nn                    # Neural network building blocks
import torch.optim as optim              # Optimizers (e.g. Adam)
from torchvision import datasets, transforms  # Ready-made datasets & image tools
from torch.utils.data import DataLoader  # Loads data in batches
import matplotlib.pyplot as plt          # For plotting results


# --- STEP 2: Configuration (easy to tweak) ---
BATCH_SIZE   = 64     # How many images to process at once
LEARNING_RATE = 0.001 # How fast the model learns (smaller = safer but slower)
NUM_EPOCHS   = 5      # How many times to go through ALL training data
NUM_CLASSES  = 10     # Digits 0-9 → 10 output classes


# --- STEP 3: Prepare the data ---
# "transforms" convert raw images into tensors the model can use.
# Normalize makes pixel values go from [0,255] → roughly [-1, 1],
# which helps the model train more stably.
transform = transforms.Compose([
    transforms.ToTensor(),                        # Convert PIL image → PyTorch tensor
    transforms.Normalize((0.1307,), (0.3081,))   # Normalize: (mean,), (std,)
])

# Download the MNIST dataset (60,000 training + 10,000 test images)
train_dataset = datasets.MNIST(
    root='./data',      # Folder to save/load data
    train=True,         # We want the training split
    download=True,      # Download if not already present
    transform=transform # Apply our preprocessing
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,        # We want the test split (unseen data)
    download=True,
    transform=transform
)

# DataLoader feeds data in small batches (more memory efficient)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples : {len(train_dataset)}")
print(f"Test samples     : {len(test_dataset)}")


# --- STEP 4: Build the Neural Network ---
# We're building a CNN (Convolutional Neural Network).
# CNNs are great at images because they look for patterns (edges, shapes)
# in small local regions instead of the whole image at once.

class SimpleCNN(nn.Module):
    """
    A simple CNN with:
      - 1 Convolutional layer  (learns to detect features like edges)
      - 1 MaxPooling layer     (shrinks the image, keeps important info)
      - 2 Fully Connected layers (makes the final prediction)
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # --- Convolutional Block ---
        # Conv2d(in_channels, out_channels, kernel_size)
        # in_channels=1  → grayscale image (1 color channel)
        # out_channels=32 → learn 32 different filters/features
        # kernel_size=3  → each filter looks at a 3×3 pixel region
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)

        # ReLU activation: turns all negative values to 0
        # Adds "non-linearity" so the model can learn complex patterns
        self.relu = nn.ReLU()

        # MaxPool2d(kernel_size, stride)
        # Takes the MAX value in each 2×2 region → halves the image size
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Fully Connected Block ---
        # After conv+pool, a 28×28 image becomes 32 feature maps of 13×13 each
        # 32 × 13 × 13 = 5408 values flattened into a 1D vector
        self.fc1 = nn.Linear(32 * 13 * 13, 128)   # 5408 inputs → 128 neurons
        self.fc2 = nn.Linear(128, NUM_CLASSES)     # 128 neurons → 10 outputs (one per digit)

        # Dropout randomly "turns off" 25% of neurons during training
        # This prevents over-fitting (memorizing training data)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        """
        This defines how data flows through the network.
        x starts as shape: [batch, 1, 28, 28]
        """
        # Convolution → ReLU → MaxPool
        x = self.pool(self.relu(self.conv1(x)))
        # Shape is now: [batch, 32, 13, 13]

        # Flatten: convert the 3D feature maps into a 1D vector
        # -1 means "figure out this dimension automatically"
        x = x.view(-1, 32 * 13 * 13)
        # Shape is now: [batch, 5408]

        # Fully connected layer 1 with ReLU and dropout
        x = self.dropout(self.relu(self.fc1(x)))
        # Shape is now: [batch, 128]

        # Fully connected layer 2 → raw scores for each of the 10 digits
        x = self.fc2(x)
        # Shape is now: [batch, 10]

        return x


# --- STEP 5: Set up training tools ---

# Check if a GPU is available; otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

# Create an instance of our model and move it to the device
model = SimpleCNN().to(device)
print(model)  # Print the model architecture

# Loss function: CrossEntropyLoss is standard for multi-class classification
# It measures how "wrong" the model's predictions are
criterion = nn.CrossEntropyLoss()

# Optimizer: Adam automatically adjusts the learning rate during training
# It's a good default choice for beginners
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# --- STEP 6: Training loop ---
# "Training" = repeatedly showing the model examples + correcting its mistakes

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()            # Set model to training mode (enables dropout etc.)
    total_loss = 0
    correct    = 0
    total      = 0

    for batch_idx, (images, labels) in enumerate(loader):
        # Move data to GPU/CPU
        images, labels = images.to(device), labels.to(device)

        # 1. Zero out gradients from previous step (important!)
        optimizer.zero_grad()

        # 2. Forward pass: get model predictions
        outputs = model(images)

        # 3. Calculate how wrong we are (loss)
        loss = criterion(outputs, labels)

        # 4. Backward pass: compute gradients
        loss.backward()

        # 5. Update model weights using the gradients
        optimizer.step()

        # Track accuracy
        _, predicted = torch.max(outputs, 1)   # Get class with highest score
        total   += labels.size(0)
        correct += (predicted == labels).sum().item()
        total_loss += loss.item()

        # Print progress every 200 batches
        if (batch_idx + 1) % 200 == 0:
            print(f"  Batch {batch_idx+1}/{len(loader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Acc: {100*correct/total:.1f}%")

    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


# --- STEP 7: Evaluation loop ---
# After each epoch, check how the model does on UNSEEN test data

def evaluate(model, loader, criterion, device):
    model.eval()   # Set to eval mode (disables dropout etc.)
    total_loss = 0
    correct    = 0
    total      = 0

    with torch.no_grad():   # No need to compute gradients during evaluation
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs, 1)
            total      += labels.size(0)
            correct    += (predicted == labels).sum().item()
            total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


# --- STEP 8: Run training ---
history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

print("\n========== TRAINING STARTED ==========")
for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")

    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    test_loss,  test_acc  = evaluate(model, test_loader, criterion, device)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)

    print(f"\nEpoch {epoch} Summary:")
    print(f"  Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:.2f}%")
    print(f"  Test  Loss: {test_loss:.4f} | Test  Accuracy: {test_acc:.2f}%")

print("\n========== TRAINING COMPLETE ==========")


# --- STEP 9: Plot training results ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Loss curve
ax1.plot(history["train_loss"], label="Train Loss", marker="o")
ax1.plot(history["test_loss"],  label="Test Loss",  marker="s")
ax1.set_title("Loss over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy curve
ax2.plot(history["train_acc"], label="Train Accuracy", marker="o")
ax2.plot(history["test_acc"],  label="Test Accuracy",  marker="s")
ax2.set_title("Accuracy over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_results.png", dpi=120)
plt.show()
print("\nPlot saved as training_results.png")


# --- STEP 10: Make a prediction on a single image ---
# Grab one test image and see what the model thinks

model.eval()
sample_image, sample_label = test_dataset[0]          # First test image
sample_image = sample_image.unsqueeze(0).to(device)   # Add batch dimension: [1,1,28,28]

with torch.no_grad():
    output = model(sample_image)
    probabilities = torch.softmax(output, dim=1)       # Convert scores to probabilities
    predicted_digit = torch.argmax(probabilities).item()
    confidence = probabilities[0][predicted_digit].item() * 100

print(f"\nSingle Image Prediction:")
print(f"  True label    : {sample_label}")
print(f"  Predicted     : {predicted_digit}")
print(f"  Confidence    : {confidence:.1f}%")
print(f"  Correct?      : {'✅ Yes' if predicted_digit == sample_label else '❌ No'}")


# --- STEP 11: Save the trained model ---
torch.save(model.state_dict(), "mnist_cnn_model.pth")
print("\nModel saved to mnist_cnn_model.pth")