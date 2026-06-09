import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, Dataset
from sklearn.model_selection import train_test_split
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os


os.makedirs("outputs/gradcam/multiclass", exist_ok=True)
os.makedirs("outputs/gradcam/binary",     exist_ok=True)


if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")





# ResNet18 pretrained on ImageNet at 224x224 with same mean/std values

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

resnet_val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


# Same split used:
#   70% train / 15% val / 15% test  random_state=42

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "data/EuroSAT_RGB")

full_dataset = datasets.ImageFolder(root=DATA_PATH)

labels  = [label for _, label in full_dataset.samples]
indices = list(range(len(full_dataset)))

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30, stratify=labels, random_state=42
)
temp_labels = [labels[i] for i in temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_labels, random_state=42
)


full_dataset.transform = resnet_val_test_transform

test_subset   = Subset(full_dataset, test_idx)
test_loader   = DataLoader(test_subset, batch_size=32, shuffle=False,
                           num_workers=0, pin_memory=False)

CLASS_NAMES   = full_dataset.classes          
print(f"Classes      : {CLASS_NAMES}")
print(f"Test samples : {len(test_subset)}")


# Binary label mapping
# Urban  = Highway, Industrial, Residential   label 1
# Non-Urban = all others                      label 0

URBAN_CLASSES = {"Highway", "Industrial", "Residential"}

binary_map = {
    idx: (1 if name in URBAN_CLASSES else 0)
    for idx, name in enumerate(CLASS_NAMES)
}

BINARY_CLASS_NAMES = ["Non-Urban", "Urban"]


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

binary_test_dataset = BinarySubset(test_subset, binary_map)
binary_test_loader  = DataLoader(binary_test_dataset, batch_size=32,
                                 shuffle=False, num_workers=0, pin_memory=False)

# Models
def build_resnet18_multiclass(num_classes=10):
    """
    ResNet18 with a two-layer FC head replacing the original 1000-class layer.
    Matches resnet18_multiclass.py build_resnet18().
    """
    model = models.resnet18(weights=None)          # weights loaded from checkpoint
    in_features = model.fc.in_features             # 512
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    return model


def build_resnet18_binary(num_classes=2):
    """
    ResNet18 with a two-layer fully connected head for binary classification.
    Matches resnet_binary_classifier.py build_resnet18_binary().
    """
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features             
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)                
    )
    return model


print("\nLoading multiclass checkpoint …")
model_multiclass = build_resnet18_multiclass(num_classes=10).to(DEVICE)
model_multiclass.load_state_dict(
    torch.load("models/model2_resnet18_best.pth", map_location=DEVICE)
)
model_multiclass.eval()
print("models/model2_resnet18_best.pth loaded")

print("Loading binary checkpoint …")
model_binary = build_resnet18_binary(num_classes=2).to(DEVICE)
model_binary.load_state_dict(
    torch.load("models/model3_resnet18_binary_best.pth", map_location=DEVICE)
)
model_binary.eval()
print("models/model3_resnet18_binary_best.pth loaded")


# Reverses ImageNet normalisation so the raw RGB [0,1] tensor can be 
# used as a float32 overlay image for show_cam_on_image().

def denormalize_image(tensor):

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)
    img  = tensor.numpy().transpose(1, 2, 0)        # CHW to HWC
    img  = img * std + mean                          # reverse normalisation
    img  = np.clip(img, 0.0, 1.0)
    return img.astype(np.float32)


# Use pytorch-grad-cam with the last residual block (layer4[-1])
# as the target layer standard choice for ResNet because it is the
# deepest convolutional layer and retains the richest spatial semantics

def generate_gradcam(model, input_tensor, target_class):
    """
    model        : trained ResNet18 (eval mode)
    input_tensor : (1, C, H, W) normalised tensor on DEVICE
    target_class : int — class index to explain

    returns: (H, W, 3) float32 numpy array — Grad-CAM overlay
    """
    target_layers = [model.layer4[-1]]

    # input_tensor must be on CPU for pytorch-grad-cam internal numpy ops
    cam = GradCAM(model=model, target_layers=target_layers)

    # ClassifierOutputTarget scores the logit for target_class
    targets    = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(
        input_tensor=input_tensor.cpu(),
        targets=targets
    )[0]                                             # shape: (H, W)

    # Retrieve denormalised RGB image for overlay
    raw_image = denormalize_image(input_tensor.squeeze(0).cpu())

    # show_cam_on_image blends the heatmap over the RGB image
    cam_overlay = show_cam_on_image(raw_image, grayscale_cam, use_rgb=True)
    return raw_image, cam_overlay                    # both (H, W, 3) float/uint8


# Produces a side-by-side figure: original image, Grad-CAM overlay.

def save_gradcam_visualization(raw_image, cam_overlay,
                               true_label, pred_label,
                               save_path, dpi=200):
    """
    raw_image   : (H, W, 3) float32 [0,1]
    cam_overlay : (H, W, 3) uint8 [0,255]
    true_label  : str
    pred_label  : str
    save_path   : full path
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].imshow(raw_image)
    axes[0].set_title("Original Image", fontsize=12, fontweight='bold')
    axes[0].axis("off")

    axes[1].imshow(cam_overlay)
    axes[1].set_title("Grad-CAM Overlay", fontsize=12, fontweight='bold')
    axes[1].axis("off")

    # Colour-coded super-title: green if correct, red if wrong
    colour = "green" if true_label == pred_label else "red"
    fig.suptitle(
        f"True: {true_label}   |   Predicted: {pred_label}",
        fontsize=13, fontweight='bold', color=colour, y=1.01
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved → {save_path}")


# For each of the 10 EuroSAT classes find the first test image that
# the multiclass ResNet18 classifies correctly, then run Grad-CAM.

print("\n" + "="*65)
print("SECTION 1 — Multiclass Grad-CAM (10 classes)")
print("="*65)

# dict: class_index → (input_tensor (1,C,H,W), true_class_idx)
found_multiclass = {}          # class_idx → tensor
TOTAL_CLASSES    = 10

model_multiclass.eval()

with torch.no_grad():
    for batch_tensors, batch_labels in test_loader:
        if len(found_multiclass) == TOTAL_CLASSES:
            break

        batch_tensors = batch_tensors.to(DEVICE)
        outputs       = model_multiclass(batch_tensors)
        _, predictions = outputs.max(1)

        for i in range(len(batch_labels)):
            true_cls = batch_labels[i].item()
            pred_cls = predictions[i].item()

            # Keep only correctly classified samples not yet found
            if true_cls == pred_cls and true_cls not in found_multiclass:
                # Store as (1, C, H, W) on CPU to avoid holding GPU memory
                found_multiclass[true_cls] = batch_tensors[i:i+1].cpu()

            if len(found_multiclass) == TOTAL_CLASSES:
                break

print(f"Found correctly classified examples for "
      f"{len(found_multiclass)}/{TOTAL_CLASSES} classes.")

# Generate and save Grad-CAM for each found class
for class_idx in sorted(found_multiclass.keys()):
    class_name   = CLASS_NAMES[class_idx]
    input_tensor = found_multiclass[class_idx].to(DEVICE)

    print(f"\n  [{class_idx:2d}] {class_name}")

    # Run Grad-CAM - target is the true (and correctly predicted) class
    raw_image, cam_overlay = generate_gradcam(
        model_multiclass, input_tensor, target_class=class_idx
    )

    # Confirm prediction for the title
    with torch.no_grad():
        logits = model_multiclass(input_tensor)
        pred_idx = logits.argmax(1).item()
    pred_name = CLASS_NAMES[pred_idx]

    save_path = os.path.join("outputs/gradcam/multiclass",
                             f"{class_name}_gradcam.png")
    save_gradcam_visualization(
        raw_image, cam_overlay,
        true_label=class_name,
        pred_label=pred_name,
        save_path=save_path
    )

print(f"\nAll multiclass Grad-CAM images saved to outputs/gradcam/multiclass/")


# Find one correctly classified Urban example and one Non-Urban
# example from the binary test set, then run Grad-CAM on each
print("\n" + "="*65)
print("SECTION 2 — Binary Grad-CAM (Urban vs Non-Urban)")
print("="*65)

# dict: binary_label (0 or 1) → input_tensor (1,C,H,W)
found_binary = {}
BINARY_LABELS = {0: "Non-Urban", 1: "Urban"}

model_binary.eval()

# We iterate the binary test loader but need the original multiclass
# labels to report the specific land-use class in the title.
# We therefore zip binary_test_dataset with its underlying test_subset
# which still carries the original 10-class labels.
with torch.no_grad():
    for batch_idx, (batch_tensors, batch_binary_labels) in enumerate(binary_test_loader):
        if len(found_binary) == 2:
            break

        batch_tensors = batch_tensors.to(DEVICE)
        outputs       = model_binary(batch_tensors)
        _, predictions = outputs.max(1)

        for i in range(len(batch_binary_labels)):
            true_bin = batch_binary_labels[i].item()
            pred_bin = predictions[i].item()

            if true_bin == pred_bin and true_bin not in found_binary:
                found_binary[true_bin] = batch_tensors[i:i+1].cpu()

            if len(found_binary) == 2:
                break

print(f"Found correctly classified examples for "
      f"{len(found_binary)}/2 binary classes.")

# Generate and save Grad-CAM for Urban and Non-Urban
label_to_filename = {0: "nonurban_gradcam.png", 1: "urban_gradcam.png"}

for bin_label in sorted(found_binary.keys()):
    bin_name     = BINARY_CLASS_NAMES[bin_label]
    input_tensor = found_binary[bin_label].to(DEVICE)

    print(f"\n  Binary class: {bin_name} (label={bin_label})")

    raw_image, cam_overlay = generate_gradcam(
        model_binary, input_tensor, target_class=bin_label
    )

    with torch.no_grad():
        logits   = model_binary(input_tensor)
        pred_bin = logits.argmax(1).item()
    pred_name = BINARY_CLASS_NAMES[pred_bin]

    save_path = os.path.join("outputs/gradcam/binary",
                             label_to_filename[bin_label])
    save_gradcam_visualization(
        raw_image, cam_overlay,
        true_label=bin_name,
        pred_label=pred_name,
        save_path=save_path
    )
