import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets, transforms, models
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
NUM_CLASSES    = 2           # Urban (1) vs Non-Urban (0)
EPOCHS_PHASE1  = 5           # Freeze backbone, train FC only
EPOCHS_PHASE2  = 15          # Unfreeze all, fine-tune with low LR
BATCH_SIZE     = 32
LR_PHASE1      = 0.001       # Higher LR for FC layer only
LR_PHASE2      = 0.0001      # Low LR for full fine-tuning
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
# Design decision:
# EuroSAT has 10 classes loaded alphabetically by ImageFolder.
# We define Urban as classes with clear human infrastructure:
#   Highway, Industrial, Residential → label 1 (Urban)
#   All others → label 0 (Non-Urban)
# This split is semantically meaningful and produces a reasonably
# balanced dataset (~3000 urban vs ~24000 non-urban images),
# which we address by checking class weights below.
# -----------------------------
URBAN_CLASSES = {"Highway", "Industrial", "Residential"}

# Maps original 10-class index → binary label (built after loading dataset)
# We construct this dynamically from full_dataset.classes so it is robust
# to any ordering ImageFolder happens to use on a given OS.
def build_binary_map(class_names):
    """Returns dict: original_label_index -> binary_label (0 or 1)"""
    return {
        idx: (1 if name in URBAN_CLASSES else 0)
        for idx, name in enumerate(class_names)
    }

# -----------------------------
# CUSTOM DATASET WRAPPER
# Wraps a Subset and remaps its labels to binary on the fly.
# Design decision:
# We do NOT restructure the folder or copy files.
# Instead we intercept __getitem__ and swap the label.
# This keeps preprocessing identical to the multiclass pipeline,
# making train/val/test splits exactly comparable (same random_state=42).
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
# Same as teammate's ResNet script:
# - 224x224 input: required by ResNet18 pretrained on ImageNet
# - ImageNet mean/std: must match pretraining normalisation
# - Same augmentations for fair comparison
# -----------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

resnet_train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

resnet_val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# -----------------------------
# LOAD DATASET & SPLIT
# Identical stratified split to teammate's multiclass script
# (same random_state=42, same 70/15/15 ratio)
# so train/val/test indices are directly comparable.
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

full_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "data/EuroSAT_RGB")
)

binary_map  = build_binary_map(full_dataset.classes)
labels      = [label for _, label in full_dataset.samples]
indices     = list(range(len(full_dataset)))

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30, stratify=labels, random_state=42
)
temp_labels = [labels[i] for i in temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
)

# Apply transforms via dataset attribute (same pattern as teammate)
train_subset = Subset(full_dataset, train_idx)
val_subset   = Subset(full_dataset, val_idx)
test_subset  = Subset(full_dataset, test_idx)

train_subset.dataset.transform = resnet_train_transform
val_subset.dataset.transform   = resnet_val_test_transform
test_subset.dataset.transform  = resnet_val_test_transform

# Wrap Subsets to remap labels to binary
train_dataset = BinarySubset(train_subset, binary_map)
val_dataset   = BinarySubset(val_subset,   binary_map)
test_dataset  = BinarySubset(test_subset,  binary_map)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print(f"\nDataset Split — Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# -----------------------------
# CLASS DISTRIBUTION CHECK
# Design decision:
# EuroSAT has 3 urban classes (Highway, Industrial, Residential = ~8,000 imgs)
# vs 7 non-urban classes (~19,000 imgs) — roughly 30/70 split.
# This is a mild imbalance. We use class-weighted CrossEntropyLoss
# to prevent the model from being biased toward the majority (Non-Urban).
# Weight formula: total_samples / (num_classes * class_count)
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
# MODEL — ResNet18 for Binary Classification
# Design decisions:
# - Same ResNet18 backbone as teammate's multiclass model → fair comparison
# - FC head outputs 2 classes instead of 10
# - Same two-layer head design (Linear → ReLU → Dropout → Linear)
# - CrossEntropyLoss (not BCELoss): keeps loss function consistent
#   across both tasks, simplifying the report comparison section.
#   CrossEntropyLoss with 2 outputs is mathematically equivalent to
#   BCE with sigmoid for binary classification.
# - Weighted loss: accounts for class imbalance (more Non-Urban samples)
# - Two-phase training: identical strategy to teammate's script
# -----------------------------
def build_resnet18_binary(num_classes=2):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all pretrained layers for Phase 1
    for param in model.parameters():
        param.requires_grad = False

    # Replace FC layer with binary classification head
    in_features = model.fc.in_features   # 512 for ResNet18
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)      # 2 outputs: Non-Urban, Urban
    )
    return model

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

    model     = build_resnet18_binary(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)   # weighted for imbalance

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel            : ResNet18 (Transfer Learning — Binary)")
    print(f"Total parameters : {total_params:,}")
    print(f"Trainable params : {trainable_params:,}  (FC head only at start)")
    print(f"Task             : Binary Classification (Urban vs Non-Urban)")
    print(f"Phase 1          : {EPOCHS_PHASE1} epochs — FC head only (frozen backbone)")
    print(f"Phase 2          : {EPOCHS_PHASE2} epochs — full fine-tuning")

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  [],
        'phase':      []
    }
    best_val_acc = 0.0

    # -------------------------
    # PHASE 1: Train FC head only (backbone frozen)
    # -------------------------
    print(f"\n{'='*75}")
    print(f"PHASE 1 — Backbone FROZEN | Training FC head only | LR: {LR_PHASE1}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"{'='*75}")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>8}")
    print(f"{'='*75}")

    optimizer_p1 = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_PHASE1,
        weight_decay=1e-4
    )
    scheduler_p1 = ReduceLROnPlateau(optimizer_p1, mode='min', patience=2, factor=0.5)

    for epoch in range(1, EPOCHS_PHASE1 + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_p1, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
        scheduler_p1.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['phase'].append(1)

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model3_resnet18_binary_best.pth"))
            saved = " ✓ saved"

        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>8.4f} | {val_acc:>7.2f}%{saved}")

    # -------------------------
    # PHASE 2: Unfreeze all layers, fine-tune with low LR
    # -------------------------
    print(f"\n{'='*75}")
    print(f"PHASE 2 — Backbone UNFROZEN | Full fine-tuning | LR: {LR_PHASE2}")
    print(f"{'='*75}")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>8}")
    print(f"{'='*75}")

    for param in model.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params now: {trainable_params:,}\n")

    optimizer_p2 = optim.Adam(
        model.parameters(),
        lr=LR_PHASE2,
        weight_decay=1e-4
    )
    scheduler_p2 = ReduceLROnPlateau(optimizer_p2, mode='min', patience=3, factor=0.5)

    for epoch in range(1, EPOCHS_PHASE2 + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer_p2, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
        scheduler_p2.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['phase'].append(2)

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model3_resnet18_binary_best.pth"))
            saved = " ✓ saved"

        print(f"{epoch + EPOCHS_PHASE1:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>8.4f} | {val_acc:>7.2f}%{saved}")

    print(f"\n{'='*75}")
    print(f"Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"Checkpoint saved to      : {CHECKPOINT_DIR}/model3_resnet18_binary_best.pth")

    # -------------------------
    # TRAINING CURVES
    # -------------------------
    phase_boundary = EPOCHS_PHASE1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss', color='steelblue')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='tomato')
    ax1.axvline(x=phase_boundary - 0.5, color='gray', linestyle='--', label='Phase 1→2')
    ax1.set_title('Model 3 (ResNet18 Binary) — Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='Train Accuracy', color='steelblue')
    ax2.plot(history['val_acc'],   label='Val Accuracy',   color='tomato')
    ax2.axvline(x=phase_boundary - 0.5, color='gray', linestyle='--', label='Phase 1→2')
    ax2.set_title('Model 3 (ResNet18 Binary) — Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model3_training_curves.png'), dpi=150)
    plt.show()
    print("Training curves saved → models/model3_training_curves.png")

    # -------------------------
    # TEST SET EVALUATION
    # -------------------------
    print("\n=== Test Set Evaluation ===")
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, "model3_resnet18_binary_best.pth"),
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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=binary_class_names,
                yticklabels=binary_class_names)
    plt.title('Model 3 (ResNet18 Binary) — Confusion Matrix (Test Set)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model3_confusion_matrix.png'), dpi=150)
    plt.show()
    print("Confusion matrix saved → models/model3_confusion_matrix.png")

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
        'task':         'binary_urban_vs_nonurban'
    }
    torch.save(results, os.path.join(CHECKPOINT_DIR, 'model3_results.pth'))
    print("\nResults saved → models/model3_results.pth")
    print("(This will be used in the comparison script)") 