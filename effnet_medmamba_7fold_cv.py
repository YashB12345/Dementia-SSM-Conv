"""
7-fold CV for the EffNetMedMamba hybrid (EfficientNet-B0 + MedMamba side branch).

Copy of efficientnet_7fold_cv.py with the same data, transforms, seed, folds,
epochs, batch size and EfficientNet learning rate, so results compare directly.
Only the model (EffNetMedMamba.py), the optimizer's Mamba learning rate and the
output filenames differ.

Folds are grouped by ADNI subject (as in efficientnet_7fold_cv.py on the 3d
branch): all scans of a patient sit in exactly one of train / val / test.

Quick check: SMOKE_TEST=1 MPLBACKEND=Agg python effnet_medmamba_7fold_cv.py
Feedback variant (Mamba also feeds back into EfficientNet): FEEDBACK=1 python effnet_medmamba_7fold_cv.py
"""
import os
import random
import re
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, ConcatDataset

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import torch.nn.functional as F

from EffNetMedMamba import EffNetMedMamba, branch_report, format_branch_report

# =========================================================
# CONFIG
# =========================================================

ORIGINAL_DATASET_DIR = "/Users/yashbanerjee/PythonProjects/ReadADNIMAC/ADNI1yrReor_N4_robust_brainredo_flirt_wmmasked_normal/Axis0"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 0.001      # EfficientNet part, same as efficientnet_7fold_cv.py
MAMBA_LEARNING_RATE = 0.0001  # MedMamba branch
RANDOM_SEED = 42
N_SPLITS = 7
VAL_FRACTION = 0.3   # share of each fold's training *subjects* held out for validation

# ADNI subject ID (PTID) in the file name, e.g. 006_S_0547_I75279_... -> 006_S_0547.
SUBJECT_RE = re.compile(r"(\d{3}_S_\d{4})")

# Only image files whose name ends with this are loaded (e.g. ..._sagittal_slice090.png).
FILE_SUFFIX = "090.png"


def include_file(path):
    return path.endswith(FILE_SUFFIX)

# FEEDBACK=1: Mamba stage outputs are also gate-added back into EfficientNet.
FEEDBACK = os.environ.get("FEEDBACK") == "1"
# "effnet_mamba": the model with Mamba stage 0; keeps the two-stage "effnet_medmamba" files intact.
OUT_PREFIX = "effnet_mamba_feedback" if FEEDBACK else "effnet_mamba"

# SMOKE_TEST=1: 1 epoch on ~140 images, just to check that everything runs.
SMOKE_TEST = os.environ.get("SMOKE_TEST") == "1"
if SMOKE_TEST:
    NUM_EPOCHS = 1

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =========================================================
# TRANSFORMS
# =========================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# LOAD FULL DATASET
# =========================================================

print(f"Loading dataset...{ORIGINAL_DATASET_DIR} (only files ending in '{FILE_SUFFIX}')")
full_dataset = datasets.ImageFolder(
    root=ORIGINAL_DATASET_DIR,
    transform=test_transform,
    is_valid_file=include_file
)


full_dataset_1yr = datasets.ImageFolder(
    root=ORIGINAL_DATASET_DIR,
    transform=test_transform,
    is_valid_file=include_file
)
 
#full_dataset_2yr = datasets.ImageFolder(
#    root="/Users/yashbanerjee/Pythonprojects/ReadADNIMAC/2Yr/Axis0/ADNI2YR_N4RBFFN_sagittal_580",
#    transform=test_transform
#)
 
full_dataset = ConcatDataset([full_dataset_1yr])

class_names = full_dataset_1yr.classes
num_classes = len(class_names)

print(f"\nClasses: {class_names}")
print(f"Total samples: {len(full_dataset)}\n")

# Extract labels for stratification
#labels = np.array([label for _, label in full_dataset.samples])

# Labels straight from ImageFolder (no need to load every image to read its label)
labels = np.array(full_dataset_1yr.targets)

# Subject ID per image, used as the grouping key for every split
subject_ids = []
missing_ids = 0
for path, _ in full_dataset_1yr.samples:
    m = SUBJECT_RE.search(os.path.basename(path))
    if m is None:
        missing_ids += 1
        subject_ids.append("__img__" + path)   # can't tell its subject: its own group
    else:
        subject_ids.append(m.group(1))
if missing_ids:
    print(f"WARNING: {missing_ids}/{len(subject_ids)} file names have no ADNI subject ID "
          f"(###_S_####); each is treated as its own subject.")
_, groups = np.unique(subject_ids, return_inverse=True)

all_indices = np.arange(len(full_dataset))
if SMOKE_TEST:
    all_indices = np.sort(np.random.permutation(len(full_dataset))[:140])

print(f"Class distribution ({len(np.unique(groups[all_indices]))} subjects):")
unique, counts = np.unique(labels[all_indices], return_counts=True)
for cls_idx, count in zip(unique, counts):
    n_subj = len(np.unique(groups[all_indices][labels[all_indices] == cls_idx]))
    print(f"  {class_names[cls_idx]}: {count} samples from {n_subj} subjects\n")

# =========================================================
# 7-FOLD SUBJECT-GROUPED STRATIFIED CROSS-VALIDATION SETUP
# =========================================================

skfold = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

fold_results = {
    'accuracies': [],
    'losses': [],
    'all_preds': [],
    'all_labels': [],
    'all_probs': [],
    'epoch_val_accs': [],
    'epoch_val_losses': [],
    'branch_reports': []
}

# =========================================================
# TRAIN FUNCTION
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    loss = running_loss / len(loader)
    accuracy = correct / total

    return loss, accuracy

# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    loss = running_loss / len(loader)
    accuracy = correct / total

    return loss, accuracy

# =========================================================
# GET PREDICTIONS FUNCTION
# =========================================================

def get_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)

# =========================================================
# CROSS-VALIDATION LOOP
# =========================================================

print(f"\nStarting {N_SPLITS}-Fold Stratified Cross-Validation\n")
print("="*70)

for fold, (trval_pos, test_pos) in enumerate(
        skfold.split(all_indices, labels[all_indices], groups[all_indices])):

    print(f"\nFOLD {fold + 1}/{N_SPLITS}")
    print("-"*70)

    trval_idx, test_idx = all_indices[trval_pos], all_indices[test_pos]

    # Split the fold's training subjects into train/val (~70/30 by subject),
    # stratified by class, so no subject is in both train and val either.
    inner = StratifiedGroupKFold(n_splits=max(2, round(1 / VAL_FRACTION)),
                                 shuffle=True, random_state=RANDOM_SEED + fold)
    tr_rel, va_rel = next(inner.split(trval_idx, labels[trval_idx], groups[trval_idx]))
    train_idx, val_idx = trval_idx[tr_rel], trval_idx[va_rel]

    subj_train, subj_val, subj_test = (set(groups[i]) for i in (train_idx, val_idx, test_idx))
    assert not (subj_train & subj_test) and not (subj_val & subj_test) and not (subj_train & subj_val), \
        "a subject appears in more than one split"

    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)
    test_subset = Subset(full_dataset, test_idx)

    # Create DataLoaders with augmented transforms for training
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_subset)} images "
          f"({len(subj_train)}/{len(subj_val)}/{len(subj_test)} subjects)")

    # Initialize model for this fold
    # Same pretrained EfficientNet-B0 + classifier as efficientnet_7fold_cv.py, plus a
    # MedMamba branch whose output starts at zero (and, with FEEDBACK, zero-gated
    # feedback paths into EfficientNet).
    model = EffNetMedMamba(num_classes=num_classes, pretrained=True, feedback=FEEDBACK)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.param_groups(effnet_lr=LEARNING_RATE, mamba_lr=MAMBA_LEARNING_RATE))

    # Training loop for this fold
    best_val_acc = 0
    fold_save_path = f"best_{OUT_PREFIX}_fold{fold+1}.pth"
    epoch_val_accs = []
    epoch_val_losses = []

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, DEVICE
        )

        epoch_val_accs.append(val_acc)
        epoch_val_losses.append(val_loss)

        if (epoch + 1) % 5 == 0 or SMOKE_TEST:
            print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f} | Mamba head norm: {model.mamba_head_norm():.4f}"
                  + (" | feedback gates " + ", ".join(f"{g:.4f}" for g in model.feedback_gate_means())
                     if FEEDBACK else ""))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), fold_save_path)

    fold_results['epoch_val_accs'].append(epoch_val_accs)
    fold_results['epoch_val_losses'].append(epoch_val_losses)

    # Load best model and test
    model.load_state_dict(torch.load(fold_save_path, map_location=DEVICE))
    model.eval()

    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

    preds, labels_actual, probs = get_predictions(model, test_loader, DEVICE)

    print(f"\nFold {fold + 1} Test Accuracy: {test_acc:.7f}")
    branch = branch_report(model, test_loader, DEVICE)
    fold_results['branch_reports'].append(branch)
    print(f"Fold {fold + 1} test accuracy by branch (single-branch numbers are diagnostics only):")
    print(format_branch_report(branch))

    fold_results['accuracies'].append(test_acc)
    fold_results['losses'].append(test_loss)
    fold_results['all_preds'].extend(preds)
    fold_results['all_labels'].extend(labels_actual)
    fold_results['all_probs'].append(probs)

    # Keep last fold model for Grad-CAM visualization
    if fold < N_SPLITS - 1:
        os.remove(fold_save_path)
    else:
        print(f"Keeping Fold {fold + 1} model for Grad-CAM visualization")

print("\n" + "="*70)

# =========================================================
# CROSS-VALIDATION RESULTS SUMMARY
# =========================================================

accuracies = np.array(fold_results['accuracies'])
losses = np.array(fold_results['losses'])
all_preds = np.array(fold_results['all_preds'])
all_labels = np.array(fold_results['all_labels'])

print("\nTest Accuracy by Fold:")
for i, acc in enumerate(fold_results['accuracies']):
    print(f"  Fold {i+1}: {acc:.7f}")

print("\n" + "="*70)
print("7-FOLD STRATIFIED CROSS-VALIDATION FINAL RESULTS")
print("="*70)

print(f"\nMean Test Accuracy:  {accuracies.mean():.7f}")
print(f"Std Dev:             {accuracies.std():.7f}")
print(f"\nAccuracy Range: [{accuracies.min():.7f}, {accuracies.max():.7f}]")

print("\nTest accuracy by branch (mean over folds):")
br = fold_results['branch_reports']
for key, name in [("acc_sum", "sum (hybrid)"), ("acc_effnet", "EfficientNet only"), ("acc_mamba", "Mamba only")]:
    vals = np.array([r[key] for r in br])
    print(f"  {name:<18} {vals.mean():.4f} +/- {vals.std():.4f}")
print(f"  Mamba changed {sum(r['changed'] for r in br)} test predictions: "
      f"{sum(r['fixed'] for r in br)} fixed, {sum(r['broken'] for r in br)} broken")
if FEEDBACK:
    vals = np.array([r["acc_sum_no_feedback"] for r in br])
    print(f"  {'gates closed':<18} {vals.mean():.4f} +/- {vals.std():.4f}  (same weights, no feedback)")

print("\n" + "="*70)
print("AGGREGATE CLASSIFICATION REPORT (All Folds)")
print("="*70 + "\n")

print(classification_report(
    all_labels,
    all_preds,
    target_names=class_names
))

# =========================================================
# AGGREGATE CONFUSION MATRIX
# =========================================================

cm_array = confusion_matrix(all_labels, all_preds)

print("\nAggregate Confusion Matrix (All Folds):\n")
print(cm_array)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_array,
    display_labels=class_names
)

fig_cm, ax_cm = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax_cm, cmap="Blues", colorbar=True, values_format="d")
ax_cm.set_title("EfficientNet B0 + MedMamba - 7-Fold Cross-Validation Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_PREFIX}_confusion_matrix_7fold_efficientnet.png", dpi=200, bbox_inches="tight")
plt.show()
print("\nSaved effnet_medmamba_confusion_matrix_7fold_efficientnet.png")

# =========================================================
# ROC CURVES FOR ALL 7 FOLDS (OVERLAPPED)
# =========================================================

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

print("\n" + "="*70)
print("ROC CURVES: All 7 Folds Overlapped")
print("="*70 + "\n")

# Binarize the labels for multi-class ROC
y_bin = label_binarize(all_labels, classes=[0, 1, 2])

# Concatenate all probabilities from all folds
all_probs_concat = np.vstack(fold_results['all_probs'])

# Compute ROC curve and AUC for each class (One-vs-Rest)
fpr = dict()
tpr = dict()
roc_auc = dict()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], all_probs_concat[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])
    
    axes[i].plot(fpr[i], tpr[i], lw=2.5, label=f'ROC curve (AUC = {roc_auc[i]:.4f})',
                 color='#1f77b4')
    axes[i].plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
    axes[i].set_xlabel('False Positive Rate', fontsize=11)
    axes[i].set_ylabel('True Positive Rate', fontsize=11)
    axes[i].set_title(f'ROC Curve: {class_names[i]} (One-vs-Rest)', fontsize=12)
    axes[i].legend(loc="lower right", fontsize=10)
    axes[i].grid(alpha=0.3)
    axes[i].set_xlim([0.0, 1.0])
    axes[i].set_ylim([0.0, 1.05])

plt.tight_layout()
plt.savefig(f"{OUT_PREFIX}_roc_curves_7fold_by_class.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved effnet_medmamba_roc_curves_7fold_by_class.png")

# Compute macro-average ROC curve
fpr_macro = np.linspace(0, 1, 100)
tpr_macro = np.zeros_like(fpr_macro)

for i in range(num_classes):
    tpr_macro += np.interp(fpr_macro, fpr[i], tpr[i])

tpr_macro /= num_classes
roc_auc_macro = auc(fpr_macro, tpr_macro)

fig, ax = plt.subplots(figsize=(8, 8))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
for i in range(num_classes):
    ax.plot(fpr[i], tpr[i], lw=2, label=f'{class_names[i]} (AUC = {roc_auc[i]:.4f})',
            color=colors[i], alpha=0.7)

ax.plot(fpr_macro, tpr_macro, lw=3, label=f'Macro-Average (AUC = {roc_auc_macro:.4f})',
        color='black', linestyle='--')
ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle=':', label='Random Classifier')

ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves: All Classes (7-Fold Cross-Validation)', fontsize=14)
ax.legend(loc="lower right", fontsize=11)
ax.grid(alpha=0.3)
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])

plt.tight_layout()
plt.savefig(f"{OUT_PREFIX}_roc_curve_macro_7fold.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved effnet_medmamba_roc_curve_macro_7fold.png")

# =========================================================
# VALIDATION PROGRESS: ALL 7 FOLDS OVERLAPPED
# =========================================================

print("\n" + "="*70)
print("VALIDATION PROGRESS: All 7 Folds Overlapped by Epoch")
print("="*70 + "\n")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors_folds = plt.cm.tab10(np.linspace(0, 1, N_SPLITS))

# Plot validation accuracy
for fold_idx in range(N_SPLITS):
    axes[0].plot(range(1, NUM_EPOCHS + 1), fold_results['epoch_val_accs'][fold_idx],
                 marker='o', markersize=3, linewidth=2, label=f'Fold {fold_idx + 1}',
                 color=colors_folds[fold_idx], alpha=0.8)

axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Validation Accuracy', fontsize=12)
axes[0].set_title('Validation Accuracy Progression: All 7 Folds', fontsize=13)
axes[0].legend(loc='lower right', fontsize=10, ncol=2)
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0.6, 1.0])

# Plot validation loss
for fold_idx in range(N_SPLITS):
    axes[1].plot(range(1, NUM_EPOCHS + 1), fold_results['epoch_val_losses'][fold_idx],
                 marker='s', markersize=3, linewidth=2, label=f'Fold {fold_idx + 1}',
                 color=colors_folds[fold_idx], alpha=0.8)

axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Validation Loss', fontsize=12)
axes[1].set_title('Validation Loss Progression: All 7 Folds', fontsize=13)
axes[1].legend(loc='upper right', fontsize=10, ncol=2)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUT_PREFIX}_validation_progress_7fold_overlapped.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved effnet_medmamba_validation_progress_7fold_overlapped.png")

# Statistics on validation progression
print(f"\nValidation Accuracy Statistics by Fold:")
print(f"{'Fold':<8} {'Final Acc':<12} {'Best Acc':<12} {'Epochs to Best':<15}")
print("-"*50)

for fold_idx in range(N_SPLITS):
    val_accs = fold_results['epoch_val_accs'][fold_idx]
    final_acc = val_accs[-1]
    best_acc = max(val_accs)
    epochs_to_best = val_accs.index(best_acc) + 1
    
    print(f"Fold {fold_idx + 1:<3} {final_acc:<12.4f} {best_acc:<12.4f} {epochs_to_best:<15}")

# =========================================================
# GRAD-CAM CLASS
# =========================================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, target_class]
        score.backward(retain_graph=True)

        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def unnormalize(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def overlay_cam_on_image(rgb_image, cam, alpha=0.4):
    cam_resized = np.array(
        F.interpolate(
            torch.tensor(cam)[None, None, ...],
            size=rgb_image.shape[:2],
            mode="bilinear",
            align_corners=False
        )[0, 0]
    )
    heatmap = cm.jet(cam_resized)[..., :3]
    overlay = (1 - alpha) * rgb_image + alpha * heatmap
    return np.clip(overlay, 0, 1)


def plot_per_class_gradcam(model, input_tensor, rgb_image, class_names,
                            target_layer, true_label=None, pred_label=None,
                            save_path=None):
    gradcam = GradCAM(model, target_layer)

    fig, axes = plt.subplots(1, len(class_names) + 1, figsize=(4 * (len(class_names) + 1), 4))

    axes[0].imshow(rgb_image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, cls_name in enumerate(class_names):
        cam = gradcam.generate(input_tensor, target_class=i)
        overlay = overlay_cam_on_image(rgb_image, cam)

        axes[i + 1].imshow(overlay)
        axes[i + 1].set_title(f"{cls_name}-targeted CAM")
        axes[i + 1].axis("off")

    suptitle = ""
    if true_label is not None:
        suptitle += f"True: {class_names[true_label]}  "
    if pred_label is not None:
        suptitle += f"Pred: {class_names[pred_label]}"
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# =========================================================
# GRAD-CAM VISUALIZATION FROM LAST FOLD
# =========================================================

print("\n" + "="*70)
print("GENERATING GRAD-CAM VISUALIZATIONS (from last fold's best model)")
print("="*70)

model_last = EffNetMedMamba(num_classes=num_classes, pretrained=False, feedback=FEEDBACK)
model_last = model_last.to(DEVICE)

# Note: Reload best model from last fold
model_last.load_state_dict(torch.load(f"best_{OUT_PREFIX}_fold{N_SPLITS}.pth", map_location=DEVICE))
model_last.eval()
target_layer = model_last.features[-1]

# Create new test loader with augmented data for visualization
# Examples come from the last fold's test subjects (test_subset is left over from
# the CV loop), so the model has never seen these patients' scans.
test_loader_aug = DataLoader(test_subset, batch_size=1, shuffle=False)

shown_classes = set()
num_gradcam_examples = num_classes

for images, labels in test_loader_aug:
    for i in range(images.size(0)):
        label = labels[i].item()
        if label in shown_classes:
            continue

        input_tensor = images[i:i+1].clone().to(DEVICE)
        input_tensor.requires_grad_(False)

        with torch.enable_grad():
            output = model_last(input_tensor)
            pred_label = output.argmax(dim=1).item()

        rgb_image = unnormalize(images[i])

        save_path = f"{OUT_PREFIX}_gradcam_7fold_{class_names[label]}_example.png"
        plot_per_class_gradcam(
            model_last, input_tensor, rgb_image, class_names,
            target_layer=target_layer,
            true_label=label, pred_label=pred_label,
            save_path=save_path
        )
        print(f"Saved {save_path}")

        shown_classes.add(label)

    if len(shown_classes) == num_gradcam_examples:
        break

print("\n" + "="*70)
print("Finished 7-Fold Stratified Cross-Validation Analysis")
print("="*70)