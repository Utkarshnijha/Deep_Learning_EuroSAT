import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

# -----------------------------
# TRANSFORMS
# -----------------------------
MEAN = [0.3452, 0.3811, 0.4086]
STD  = [0.1465, 0.1049, 0.0894]

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

val_test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# -----------------------------
# LOAD & SPLIT
# -----------------------------
full_dataset = datasets.ImageFolder(root='data/EuroSAT_RGB')

labels  = [label for _, label in full_dataset.samples]
indices = list(range(len(full_dataset)))

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30, stratify=labels, random_state=42
)
temp_labels = [labels[i] for i in temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
)

train_dataset = Subset(full_dataset, train_idx)
val_dataset   = Subset(full_dataset, val_idx)
test_dataset  = Subset(full_dataset, test_idx)

train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform   = val_test_transform
test_dataset.dataset.transform  = val_test_transform

# -----------------------------
# DATALOADERS — outside if __name__ so they are available on import
# -----------------------------
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

if __name__ == '__main__':
    print("=== Dataset Split (Stratified) ===")
    print("Train:", len(train_dataset))
    print("Val:  ", len(val_dataset))
    print("Test: ", len(test_dataset))

    imgs, lbls = next(iter(train_loader))
    print("\n=== Batch Check ===")
    print("Image batch shape:", imgs.shape)
    print("Label batch shape:", lbls.shape)
    print("Pixel range after norm: [{:.2f}, {:.2f}]".format(imgs.min().item(), imgs.max().item()))