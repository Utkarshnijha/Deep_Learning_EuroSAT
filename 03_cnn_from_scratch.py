import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
import sys

# -----------------------------
# PATH SETUP — import preprocessing
# -----------------------------
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_preprocessing import (
    train_loader, val_loader, test_loader,
    full_dataset, train_dataset, val_dataset, test_dataset
)

# -----------------------------
# CONFIG
# -----------------------------
NUM_CLASSES    = 10
EPOCHS         = 30
LEARNING_RATE  = 0.001
CHECKPOINT_DIR = "models"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# M1 Mac: use MPS if available, else CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# -----------------------------
# MODEL ARCHITECTURE
# -----------------------------
# Design decisions:
# - 4 Conv blocks with progressively increasing filters (32→64→128→256):
#   early layers learn low-level features (edges, textures),
#   deeper layers learn high-level features (land-use patterns)
# - Two Conv layers per block before pooling: increases receptive field
#   without immediately reducing spatial resolution
# - BatchNorm2d after every Conv: stabilizes training, reduces internal
#   covariate shift, allows higher learning rates
# - ReLU activation: computationally efficient, avoids vanishing gradients
# - MaxPool2d(2,2): halves spatial dimensions, provides translation invariance
# - GlobalAveragePooling alternative considered but FC gives more capacity
#   for 10-class boundary learning
# - Dropout(0.5) after first FC: strong regularization for largest layer
# - Dropout(0.3) after second FC: lighter regularization closer to output
# - Adam optimizer: adaptive learning rates per parameter, robust default
# - weight_decay=1e-4: L2 regularization to further prevent overfitting
# - ReduceLROnPlateau: halves LR when val_loss stagnates (patience=3)
# - CrossEntropyLoss: combines LogSoftmax + NLLLoss, standard for multiclass
# -----------------------------

class EuroSATCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(EuroSATCNN, self).__init__()

        # Block 1: input 3x128x128 → output 32x64x64
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)          # 128 → 64
        )

        # Block 2: 32x64x64 → 64x32x32
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)          # 64 → 32
        )

        # Block 3: 64x32x32 → 128x16x16
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)          # 32 → 16
        )

        # Block 4: 128x16x16 → 256x8x8
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)          # 16 → 8
        )

        # Fully Connected Classifier: 256*8*8 → 512 → 128 → num_classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)  # raw logits — CrossEntropyLoss handles softmax
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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

    epoch_loss = running_loss / len(loader)
    epoch_acc  = 100.0 * correct / total
    return epoch_loss, epoch_acc


# -----------------------------
# EVALUATION FUNCTION (val + test)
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

    epoch_loss = running_loss / len(loader)
    epoch_acc  = 100.0 * correct / total
    return epoch_loss, epoch_acc


# -----------------------------
# MAIN
# -----------------------------
if __name__ == '__main__':

    # --- Model, Loss, Optimizer, Scheduler ---
    model     = EuroSATCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel      : EuroSATCNN (from scratch)")
    print(f"Parameters : {total_params:,}")
    print(f"Task       : Multiclass Classification (10 classes)")
    print(f"Epochs     : {EPOCHS} | LR: {LEARNING_RATE} | Batch: 32\n")

    # --- History ---
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  []
    }

    best_val_acc = 0.0

    # --- Training Loop ---
    print("=" * 75)
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>8}")
    print("=" * 75)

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
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model1_scratch_best.pth"))
            saved = " ✓ saved"

        print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>8.4f} | {val_acc:>7.2f}%{saved}")

    print("=" * 75)
    print(f"\nBest Validation Accuracy : {best_val_acc:.2f}%")
    print(f"Checkpoint saved to      : {CHECKPOINT_DIR}/model1_scratch_best.pth")

    # --- Training Curves ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='Train Loss', color='steelblue')
    ax1.plot(history['val_loss'],   label='Val Loss',   color='tomato')
    ax1.set_title('Model 1 (Scratch) — Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['train_acc'], label='Train Accuracy', color='steelblue')
    ax2.plot(history['val_acc'],   label='Val Accuracy',   color='tomato')
    ax2.set_title('Model 1 (Scratch) — Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model1_training_curves.png'), dpi=150)
    plt.show()
    print("Training curves saved → models/model1_training_curves.png")

    # --- Test Set Evaluation ---
    print("\n=== Test Set Evaluation ===")
    model.load_state_dict(torch.load(
        os.path.join(CHECKPOINT_DIR, "model1_scratch_best.pth"),
        map_location=DEVICE
    ))
    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.2f}%")

    # --- Confusion Matrix ---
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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Model 1 (Scratch) — Confusion Matrix (Test Set)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(CHECKPOINT_DIR, 'model1_confusion_matrix.png'), dpi=150)
    plt.show()
    print("Confusion matrix saved → models/model1_confusion_matrix.png")

    # --- Per-Class Report ---
    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # --- Save final results summary ---
    results = {
        'best_val_acc': best_val_acc,
        'test_acc':     test_acc,
        'test_loss':    test_loss,
        'history':      history
    }
    torch.save(results, os.path.join(CHECKPOINT_DIR, 'model1_results.pth'))
    print("\nResults saved → models/model1_results.pth")
    print("(This will be used in the comparison script later)")