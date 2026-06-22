import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
NUM_CLASSES    = 2
EPOCHS         = 30          # Single training phase (no frozen backbone)
BATCH_SIZE     = 32
LR             = 0.001
CHECKPOINT_DIR = "models"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# M1/M2 Mac MPS support — consistent with teammate's script
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# -----------------------------
# BINARY LABEL MAPPING
# Identical to ResNet binary script — same Urban definition
# so both binary models are solving the exact same task
# -----------------------------
URBAN_CLASSES = {"Highway", "Industrial", "Residential"}

def build_binary_map(class_names):
    return {
        idx: (1 if name in URBAN_CLASSES else 0)
        for idx, name in enumerate(class_names)
    }

# -----------------------------
# BINARY SUBSET WRAPPER
# Identical to ResNet binary script — remaps 10-class labels
# to binary on the fly without touching any files
# -----------------------------
class BinarySubset(Dataset):
    def __init__(self, subset, binary_map):
        self.subset     = subset
        self.binary_map = binary_map

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, original_label = self.subset[idx]
        binary_label        = self.binary_map[original_label]
        return img, binary_label

# -----------------------------
# TRANSFORMS
# Design decisions:
# - 128x128: matches teammate's scratch CNN — no pretrained
#   weight constraints here, and smaller size trains faster on CPU
# - Same augmentations as teammate's scratch CNN for fair comparison:
#   horizontal/vertical flip, rotation, colour jitter
# - EuroSAT mean/std (not ImageNet): since we are training from
#   scratch there are no pretrained weights to align with, so we
#   normalise using the dataset's own statistics, which centres
#   the data correctly for random weight initialisation
# -----------------------------
EUROSAT_MEAN = [0.3452, 0.3811, 0.4086]
EUROSAT_STD  = [0.1465, 0.1049, 0.0894]

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=EUROSAT_MEAN, std=EUROSAT_STD)
])

val_test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=EUROSAT_MEAN, std=EUROSAT_STD)
])

# -----------------------------
# LOAD DATASET & SPLIT
# Identical stratified split to all other scripts
# (same random_state=42, same 70/15/15 ratio)
# ensures train/val/test images are the same across all four models
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

full_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "data/EuroSAT_RGB")
)

binary_map = build_binary_map(full_dataset.classes)
labels     = [label for _, label in full_dataset.samples]
indices    = list(range(len(full_dataset)))

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30, stratify=labels, random_state=42
)
temp_labels = [labels[i] for i in temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
)

train_subset = Subset(full_dataset, train_idx)
val_subset   = Subset(full_dataset, val_idx)
test_subset  = Subset(full_dataset, test_idx)

train_subset.dataset.transform = train_transform
val_subset.dataset.transform   = val_test_transform
test_subset.dataset.transform  = val_test_transform

train_dataset = BinarySubset(train_subset, binary_map)
val_dataset   = BinarySubset(val_subset,   binary_map)
test_dataset  = BinarySubset(test_subset,  binary_map)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print(f"\nDataset Split — Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# -----------------------------
# CLASS WEIGHTS
# Same imbalance as binary ResNet task (~30/70 Urban/Non-Urban)
# Same weighting formula for a fair comparison between the two
# binary models — only the architecture differs
# -----------------------------
def compute_class_weights(dataset, num_classes, device):
    counts = torch.zeros(num_classes)
    for _, label in dataset:
        counts[label] += 1
    total   = counts.sum()
    weights = total / (num_classes * counts)
    print(f"\nClass Distribution:")
    print(f"  Non-Urban (0): {int(counts[0])} samples  |  weight: {weights[0]:.4f}")
    print(f"  Urban     (1): {int(counts[1])} samples  |  weight: {weights[1]:.4f}")
    return weights.to(device)

class_weights = compute_class_weights(train_dataset, NUM_CLASSES, DEVICE)

# -----------------------------
# MODEL — CNN from Scratch
# Design decisions:
# - Three Conv blocks: each block = Conv2d → BatchNorm → ReLU → MaxPool
#   Progressively deeper feature hierarchy:
#   Block 1 (3→32):  low-level features — edges, colour gradients
#   Block 2 (32→64): mid-level features — textures, simple patterns
#   Block 3 (64→128): high-level features — structural patterns
#   (roads, rooftops, vegetation textures)
#
# - BatchNorm after every Conv: stabilises training with random init,
#   reduces sensitivity to learning rate, acts as mild regulariser.
#   Not needed in ResNet (already has BN built in).
#
# - ReLU activation: introduces non-linearity, computationally cheap,
#   avoids vanishing gradient vs sigmoid/tanh
#
# - MaxPooling (2x2): halves spatial dimensions after each block,
#   reduces computation and introduces translation invariance —
#   a road patch in the top-left vs bottom-right should give same result
#
# - AdaptiveAvgPool before FC: collapses spatial dimensions to 1x1
#   regardless of input size. Makes architecture input-size agnostic
#   and reduces parameter count vs a large Flatten→Linear.
#
# - FC head: Linear(128→64) → ReLU → Dropout(0.5) → Linear(64→2)
#   Dropout 0.5 (higher than ResNet's 0.3): scratch CNNs overfit more
#   easily since they have no pretrained regularisation built in
#
# - CrossEntropyLoss: same as ResNet binary — keeps loss function
#   consistent across all models for fair comparison
# -----------------------------
class BinaryCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(BinaryCNN, self).__init__()

        # Block 1: 3 → 32 channels, 128x128 → 64x64
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Block 2: 32 → 64 channels, 64x64 → 32x32
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Block 3: 64 → 128 channels, 32x32 → 16x16
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Global average pool: 128 x 16x16 → 128 x 1x1
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x

# -----------------------------
# TRAINING FUNCTION
# -----------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs  = model(imgs)
        loss     = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted  = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += labels.size(0)

    return running_loss / len(loader), 100.0 * correct / total

# -----------------------------
# EVALUATION FUNCTION
# -----------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs      = model(imgs)
            loss         = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted  = outputs.max(1)
            correct      += predicted.eq(labels).sum().item()
            total        += labels.size(0)

    return running_loss / len(loader), 100.0 * correct / total

# -----------------------------
# MAIN
# -----------------------------
if __name__ == '__main__':

    model     = BinaryCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())

    print(f"\nModel            : CNN from Scratch (Binary)")
    print(f"Total parameters : {total_params:,}")
    print(f"Task             : Binary Classification (Urban vs Non-Urban)")
    print(f"Epochs           : {EPOCHS}")
    print(f"Learning Rate    : {LR}  (with ReduceLROnPlateau)")

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  []
    }
    best_val_acc = 0.0

    print(f"\n{'='*75}")
    print(f"TRAINING — Single phase, all weights from random init | LR: {LR}")
    print(f"{'='*75}")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>8}")
    print(f"{'='*75}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model4_cnn_binary_best.pth"))
            saved = " ✓ saved"

        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>8.4f} | {val_acc:>7.2f}%{saved}")

    print(f"\n{'='*75}")
    print(f"Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"Checkpoint saved to      : {CHECKPOINT_DIR}/model4_cnn_binary_best.pth")

    # -------------------------
    # TRAINING CURVES
    # -------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss', color='steelblue')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='tomato')
    ax1.set_title('Model 4 (CNN Binary Scratch) — Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='Train Accuracy', color='steelblue')
    ax2.plot(history['val_acc'],   label='Val Accuracy',   color='tomato')
    ax2.set_title('Model 4 (CNN Binary Scratch) — Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model4_training_curves.png'), dpi=150)
    plt.show()
    print("Training curves saved → models/model4_training_curves.png")

    # -------------------------
    # TEST SET EVALUATION
    # -------------------------
    print("\n=== Test Set Evaluation ===")
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, "model4_cnn_binary_best.pth"),
        map_location=DEVICE
    ))
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.2f}%")

    # -------------------------
    # CONFUSION MATRIX
    # -------------------------
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs    = imgs.to(DEVICE)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    binary_class_names = ["Non-Urban", "Urban"]
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=binary_class_names,
                yticklabels=binary_class_names)
    plt.title('Model 4 (CNN Binary Scratch) — Confusion Matrix (Test Set)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model4_confusion_matrix.png'), dpi=150)
    plt.show()
    print("Confusion matrix saved → models/model4_confusion_matrix.png")

    # -------------------------
    # CLASSIFICATION REPORT
    # -------------------------
    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=binary_class_names))

    # -------------------------
    # SAVE RESULTS FOR COMPARISON SCRIPT
    # -------------------------
    results = {
        'best_val_acc': best_val_acc,
        'test_acc':     test_acc,
        'test_loss':    test_loss,
        'history':      history,
        'task':         'binary_urban_vs_nonurban_scratch'
    }
    torch.save(results, os.path.join(CHECKPOINT_DIR, 'model4_results.pth'))
    print("\nResults saved → models/model4_results.pth")
    print("(This will be used in the comparison script)")