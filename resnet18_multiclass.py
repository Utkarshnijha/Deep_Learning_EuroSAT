import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
NUM_CLASSES    = 10
EPOCHS_PHASE1  = 5       # Freeze backbone, train FC only
EPOCHS_PHASE2  = 15      # Unfreeze all, fine-tune with low LR
BATCH_SIZE     = 32
LR_PHASE1      = 0.001   # Higher LR for FC layer only
LR_PHASE2      = 0.0001  # Low LR for full fine-tuning
CHECKPOINT_DIR = "models"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# M1 Mac MPS support
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# -----------------------------
# RESNET-SPECIFIC TRANSFORMS
# Design decisions:
# - Resize to 224x224: ResNet18 was pretrained on ImageNet at 224x224
#   using smaller sizes degrades pretrained feature quality
# - RandomResizedCrop: simulates different zoom levels in satellite imagery
# - Same flips/rotation as Model 1 for fair comparison
# - ImageNet mean/std: REQUIRED for pretrained ResNet — these are the exact
#   values used during ImageNet pretraining, normalizing differently would
#   misalign with pretrained feature expectations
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
# LOAD DATASET WITH RESNET TRANSFORMS
# Uses same stratified split (random_state=42) as preprocessing.py
# to ensure identical train/val/test indices across all models
# -----------------------------


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

full_dataset = datasets.ImageFolder(
    root=os.path.join(BASE_DIR, "data/EuroSAT_RGB")
)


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

train_dataset.dataset.transform = resnet_train_transform
val_dataset.dataset.transform   = resnet_val_test_transform
test_dataset.dataset.transform  = resnet_val_test_transform

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print(f"\nDataset Split — Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# -----------------------------
# MODEL — ResNet18 with Transfer Learning
# Design decisions:
# - ResNet18 chosen over ResNet50: lighter model, faster training,
#   sufficient capacity for 10-class 224x224 task
# - Pretrained on ImageNet (1000 classes, 1.2M images): strong low-level
#   feature extraction (edges, textures, shapes) directly applicable
#   to satellite imagery
# - Replace final FC layer: original outputs 1000 classes,
#   we replace with a 2-layer head for our 10 classes
# - Phase 1 (freeze): only FC head trains — protects pretrained weights
#   while the new head learns basic class separation
# - Phase 2 (unfreeze): all layers fine-tune at low LR (0.0001)
#   to adapt pretrained features to satellite domain without
#   catastrophic forgetting
# - CrossEntropyLoss: same as Model 1 for fair comparison
# -----------------------------
def build_resnet18(num_classes=10):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all pretrained layers initially (Phase 1)
    for param in model.parameters():
        param.requires_grad = False

    # Replace final FC layer with custom head
    in_features = model.fc.in_features   # 512 for ResNet18
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    # Note: only model.fc parameters have requires_grad=True at this point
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

    model     = build_resnet18(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel            : ResNet18 (Transfer Learning)")
    print(f"Total parameters : {total_params:,}")
    print(f"Task             : Multiclass Classification (10 classes)")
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
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model2_resnet18_best.pth"))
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

    # Unfreeze all layers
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
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model2_resnet18_best.pth"))
            saved = " ✓ saved"

        print(f"{epoch + EPOCHS_PHASE1:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>8.4f} | {val_acc:>7.2f}%{saved}")

    print(f"\n{'='*75}")
    print(f"Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"Checkpoint saved to      : {CHECKPOINT_DIR}/model2_resnet18_best.pth")

    # -------------------------
    # TRAINING CURVES
    # -------------------------
    total_epochs = EPOCHS_PHASE1 + EPOCHS_PHASE2
    phase_boundary = EPOCHS_PHASE1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss', color='steelblue')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='tomato')
    ax1.axvline(x=phase_boundary - 0.5, color='gray', linestyle='--', label='Phase 1→2')
    ax1.set_title('Model 2 (ResNet18) — Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='Train Accuracy', color='steelblue')
    ax2.plot(history['val_acc'],   label='Val Accuracy',   color='tomato')
    ax2.axvline(x=phase_boundary - 0.5, color='gray', linestyle='--', label='Phase 1→2')
    ax2.set_title('Model 2 (ResNet18) — Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model2_training_curves.png'), dpi=150)
    plt.show()
    print("Training curves saved → models/model2_training_curves.png")

    # -------------------------
    # TEST SET EVALUATION
    # -------------------------
    print("\n=== Test Set Evaluation ===")
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, "model2_resnet18_best.pth"),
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

    class_names = full_dataset.classes
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Model 2 (ResNet18) — Confusion Matrix (Test Set)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model2_confusion_matrix.png'), dpi=150)
    plt.show()
    print("Confusion matrix saved → models/model2_confusion_matrix.png")

    # -------------------------
    # CLASSIFICATION REPORT
    # -------------------------
    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # -------------------------
    # SAVE RESULTS FOR COMPARISON SCRIPT
    # -------------------------
    results = {
        'best_val_acc': best_val_acc,
        'test_acc':     test_acc,
        'test_loss':    test_loss,
        'history':      history
    }
    torch.save(results, os.path.join(CHECKPOINT_DIR, 'model2_results.pth'))
    print("\nResults saved → models/model2_results.pth")
    print("(This will be used in the comparison script)")