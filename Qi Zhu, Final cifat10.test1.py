import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
import sys

print("=" * 50)
print("PyTorch Environment Test")
print("=" * 50)
print(f"PyTorch version: {torch.__version__}")
print(f"Python version: {sys.version.split()[0]}")
print(f"Device: {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}")

# 1. Download and prepare CIFAR-10 dataset
print("\n1. Downloading CIFAR-10 dataset...")
start_time = time.time()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Download training and test sets
trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=32, shuffle=True)
testloader = DataLoader(testset, batch_size=32, shuffle=False)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck')

print(f"✓ Download complete! Time: {time.time() - start_time:.1f} seconds")
print(f"Training set size: {len(trainset)} images")
print(f"Test set size: {len(testset)} images")
print(f"Classes: {classes}")

# 2. Define a simple convolutional neural network
print("\n2. Creating convolutional neural network...")

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Create model
model = SimpleCNN()
print(f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}")

# 3. Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Train the model
print("\n3. Starting training (5 epochs)...")
print("-" * 50)

epochs = 5
train_losses = []
train_accuracies = []

for epoch in range(epochs):
    running_loss = 0.0
    correct = 0
    total = 0
    epoch_start = time.time()
    
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if i % 200 == 199:
            print(f'Epoch {epoch+1}, Batch {i+1:3d}, Loss: {running_loss/200:.3f}')
            running_loss = 0.0
    
    epoch_acc = 100. * correct / total
    epoch_time = time.time() - epoch_start
    print(f'Epoch {epoch+1} complete - Training accuracy: {epoch_acc:.2f}%, Time: {epoch_time:.1f} seconds')
    train_accuracies.append(epoch_acc)

print("-" * 50)
print("Training complete!")

# 5. Test the model
print("\n4. Evaluating on test set...")
correct = 0
total = 0
class_correct = list(0. for i in range(10))
class_total = list(0. for i in range(10))

with torch.no_grad():
    for data in testloader:
        images, labels = data
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Calculate accuracy for each class
        c = (predicted == labels).squeeze()
        for i in range(len(labels)):
            label = labels[i]
            class_correct[label] += c[i].item()
            class_total[label] += 1

print(f'Overall test accuracy: {100 * correct / total:.2f}%')
print("\nAccuracy per class:")
for i in range(10):
    if class_total[i] > 0:
        print(f'{classes[i]:10s}: {100 * class_correct[i] / class_total[i]:.2f}%')

# 6. Save the model
torch.save(model.state_dict(), 'cifar10_model.pth')
print("\n✓ Model saved as cifar10_model.pth")

# 7. Visualize training process
print("\n5. Plotting training curve...")
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs+1), train_accuracies, 'b-o')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training Accuracy Curve')
plt.grid(True)

# Display some test images
dataiter = iter(testloader)
images, labels = next(dataiter)

# Display images
plt.subplot(1, 2, 2)
# Show first 8 images
img_grid = torchvision.utils.make_grid(images[:8])
img_grid = img_grid / 2 + 0.5  # Denormalize
npimg = img_grid.numpy()
plt.imshow(np.transpose(npimg, (1, 2, 0)))
plt.title('Test Image Samples')
plt.axis('off')

plt.tight_layout()
plt.savefig('training_result.png')
print(f"Training curve saved as training_result.png")

try:
    plt.show()
except:
    print("Note: GUI display failed, but image was saved")

print("\n" + "=" * 50)
print("✅ Test complete! All functions working normally!")
print("=" * 50)