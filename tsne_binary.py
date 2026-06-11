# t-SNE for Binary Classification (Urban vs Non-Urban)

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

# ── Device ───────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

CHECKPOINT_DIR = "models"
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))

CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVeg', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]

URBAN_CLASSES = {"Highway", "Industrial", "Residential"}
BINARY_NAMES  = ['Non-Urban', 'Urban']
BINARY_COLORS = ['#4CAF50', '#E91E63']

def to_binary(labels_10class):
    binary = np.zeros_like(labels_10class)
    for i, name in enumerate(CLASS_NAMES):
        if name in URBAN_CLASSES:
            binary[labels_10class == i] = 1
    return binary


# ─────────────────────────────────────────────────────────────────────────────
# EuroSATCNN
# ─────────────────────────────────────────────────────────────────────────────
class EuroSATCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(EuroSATCNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(512, 128),          nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
cnn_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.3444, 0.3803, 0.4078],
                         std= [0.2037, 0.1366, 0.1148])
])
resnet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std= [0.229, 0.224, 0.225])
])

def build_test_loader(transform, batch_size=64):
    full_dataset = datasets.ImageFolder(
        root=r"C:\Users\dell\Downloads\EuroSAT_RGB\EuroSAT_RGB",
        transform=transform
    )
    labels  = [lbl for _, lbl in full_dataset.samples]
    indices = list(range(len(full_dataset)))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, stratify=labels, random_state=42
    )
    temp_labels = [labels[i] for i in temp_idx]
    _, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
    )
    return DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size,
                      shuffle=False, num_workers=0, pin_memory=False)

print("\nBuilding test loaders...")
cnn_test_loader    = build_test_loader(cnn_transform)
resnet_test_loader = build_test_loader(resnet_transform)
print(f"Test set size: {len(cnn_test_loader.dataset)} images")


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────
cnn_model = EuroSATCNN(num_classes=10).to(DEVICE)
cnn_model.load_state_dict(torch.load(
    os.path.join(CHECKPOINT_DIR, "model1_scratch_best.pth"), map_location=DEVICE))
cnn_model.eval()
print("✓ Loaded CNN weights")

resnet_model = models.resnet18(weights=None)
resnet_model.fc = nn.Sequential(
    nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, 10)
)
resnet_model.load_state_dict(torch.load(
    os.path.join(CHECKPOINT_DIR, "model2_resnet18_best.pth"), map_location=DEVICE))
resnet_model = resnet_model.to(DEVICE)
resnet_model.eval()
print("✓ Loaded ResNet-18 weights")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(model, dataloader, hook_layer):
    feats, lbls = [], []
    def _hook(module, input, output):
        out = output.detach().cpu()
        if out.dim() > 2: out = out.flatten(start_dim=1)
        feats.append(out)
    handle = hook_layer.register_forward_hook(_hook)
    with torch.no_grad():
        for imgs, batch_lbls in dataloader:
            model(imgs.to(DEVICE))
            lbls.append(batch_lbls)
    handle.remove()
    return torch.cat(feats).numpy(), torch.cat(lbls).numpy()

print("\nExtracting CNN features...")
cnn_features,    cnn_labels_10    = extract_features(cnn_model,    cnn_test_loader,    cnn_model.classifier[4])
print("Extracting ResNet features...")
resnet_features, resnet_labels_10 = extract_features(resnet_model, resnet_test_loader, resnet_model.fc[0])

cnn_labels_bin    = to_binary(cnn_labels_10)
resnet_labels_bin = to_binary(resnet_labels_10)
print(f"Urban samples    : {cnn_labels_bin.sum()}")
print(f"Non-Urban samples: {(cnn_labels_bin == 0).sum()}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. SUBSAMPLE
# ─────────────────────────────────────────────────────────────────────────────
def subsample(features, labels, n_per_class=300, seed=42):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(labels):
        class_idx = np.where(labels == c)[0]
        chosen = rng.choice(class_idx, size=min(n_per_class, len(class_idx)), replace=False)
        idx.extend(chosen)
    return features[np.array(idx)], labels[np.array(idx)]

cnn_feat_s,    cnn_lbl_s    = subsample(cnn_features,    cnn_labels_bin)
resnet_feat_s, resnet_lbl_s = subsample(resnet_features, resnet_labels_bin)
print(f"\nSubsampled to {len(cnn_lbl_s)} points for t-SNE")


# ─────────────────────────────────────────────────────────────────────────────
# 5. t-SNE
# ─────────────────────────────────────────────────────────────────────────────
def run_tsne(features, perplexity=40, max_iter=1000):
    return TSNE(n_components=2, perplexity=perplexity, max_iter=max_iter,
                random_state=42, init='pca', learning_rate='auto').fit_transform(features)

print("\nRunning t-SNE on CNN features...")
cnn_2d    = run_tsne(cnn_feat_s)
print("Running t-SNE on ResNet features...")
resnet_2d = run_tsne(resnet_feat_s)
print("t-SNE complete.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_tsne(ax, embeddings_2d, labels, title):
    for i, name in enumerate(BINARY_NAMES):
        mask = labels == i
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            color=BINARY_COLORS[i],
            label=name,
            s=10,
            alpha=0.75,
            linewidths=0
        )
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=9)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor('white')

plot_tsne(axes[0], cnn_2d,    cnn_lbl_s,
          'Custom CNN (EuroSATCNN)\nTest Accuracy: 95.19%')
plot_tsne(axes[1], resnet_2d, resnet_lbl_s,
          'Fine-tuned ResNet-18\nTest Accuracy: 98.37%')

handles = [mpatches.Patch(color=BINARY_COLORS[i], label=BINARY_NAMES[i]) for i in range(2)]
fig.legend(handles=handles, loc='lower center', ncol=2,
           fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.04))

plt.suptitle(
    't-SNE Feature Space Visualisation: Urban vs Non-Urban Classification',
    fontsize=14, fontweight='bold', y=1.01
)

plt.tight_layout()
out_path = os.path.join(CHECKPOINT_DIR, 'tsne_binary.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight')
plt.show()
print(f"\n✓ Saved: {out_path}")