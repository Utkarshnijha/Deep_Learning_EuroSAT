import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from collections import Counter

# BASIC TRANSFORM
basic_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# LOAD DATASET 
dataset = datasets.ImageFolder(
    root='data/EuroSAT_RGB',
    transform=basic_transform
)

# DATASET INFO
print("\n=== Dataset Info ===")
print("Classes:", dataset.classes)
print("Number of classes:", len(dataset.classes))
print("Total images:", len(dataset))

# CLASS DISTRIBUTION
labels = [label for _, label in dataset.samples]
class_count = Counter(labels)
print("\n=== Class Distribution ===")
for i, count in class_count.items():
    print(dataset.classes[i], ":", count)

plt.figure(figsize=(10, 5))
plt.bar(dataset.classes, list(class_count.values()))
plt.xticks(rotation=45)
plt.title("Class Distribution")
plt.tight_layout()
plt.show()

# IMAGE SHAPE CHECK
img, label = dataset[0]
print("\nImage shape:", img.shape)



# SAMPLE VISUALIZATION 
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for class_idx in range(10):
    # Find first image of each class
    sample_idx = next(i for i, (_, label) in enumerate(dataset.samples) if label == class_idx)
    img, label = dataset[sample_idx]
    ax = axes[class_idx // 5, class_idx % 5]
    ax.imshow(img.permute(1, 2, 0))
    ax.set_title(dataset.classes[label])
    ax.axis("off")
plt.tight_layout()
plt.show()