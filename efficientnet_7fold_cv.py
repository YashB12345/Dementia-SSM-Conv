import os
import random
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, ConcatDataset

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import torch.nn.functional as F

# =========================================================
# CONFIG
# =========================================================

ORIGINAL_DATASET_DIR = "/Users/yashbanerjee/PythonProjects/ReadADNIMAC/ADNI1yrReor_N4_robust_brainredo_flirt_wmmasked_normal/Axis0"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 0.001
RANDOM_SEED = 42
N_SPLITS = 5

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

# Only these slices are used; every ImageFolder below loads just these files.
def include_train_masks(path):
    return (path.endswith("slice088.png") or path.endswith("slice092.png") or path.endswith("slice090.png")
             or path.endswith("slice094.png") 
            or path.endswith("slice100.png") 
            or path.endswith("slice096.png"))


print(f"Loading dataset...{ORIGINAL_DATASET_DIR}")
full_dataset_1yr = datasets.ImageFolder(
    root=ORIGINAL_DATASET_DIR,
    transform=test_transform,
    is_valid_file=include_train_masks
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

labels = []
for idx in range(len(full_dataset)):
    # Get the label from the underlying dataset
    sample, label = full_dataset[idx]
    labels.append(label)
labels = np.array(labels)

# Shuffle dataset indices
shuffle_indices = np.random.permutation(len(full_dataset))
labels_shuffled = labels[shuffle_indices]

print(f"Class distribution:")
unique, counts = np.unique(labels_shuffled, return_counts=True)
for cls_idx, count in zip(unique, counts):
    print(f"  {class_names[cls_idx]}: {count} samples\n")

# =========================================================
# 7-FOLD STRATIFIED CROSS-VALIDATION SETUP
# =========================================================

skfold = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

fold_results = {
    'accuracies': [],
    'precisions': [],
    'recalls': [],
    'f1_scores': [],
    'losses': [],
    'all_preds': [],
    'all_labels': [],
    'all_probs': [],
    'epoch_val_accs': [],
    'epoch_val_losses': []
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

for fold, (train_idx, test_idx) in enumerate(skfold.split(shuffle_indices, labels_shuffled)):

    print(f"\nFOLD {fold + 1}/{N_SPLITS}")
    print("-"*70)

    # Map shuffled indices back to original dataset indices
    train_idx_original = shuffle_indices[train_idx]
    test_idx_original = shuffle_indices[test_idx]

    # Create subsets
    train_subset = Subset(full_dataset, train_idx_original)
    test_subset = Subset(full_dataset, test_idx_original)

    # Split training data into train/val (70/30)
    train_size = int(0.7 * len(train_subset))
    val_size = len(train_subset) - train_size

    train_indices = np.random.permutation(len(train_subset))
    train_split_idx = train_indices[:train_size]
    val_split_idx = train_indices[train_size:]

    train_dataset = Subset(train_subset, train_split_idx)
    val_dataset = Subset(train_subset, val_split_idx)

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

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_subset)}")

    # Initialize model for this fold
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop for this fold
    best_val_acc = 0
    fold_save_path = f"best_efficientnet_fold{fold+1}.pth"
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

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), fold_save_path)

    fold_results['epoch_val_accs'].append(epoch_val_accs)
    fold_results['epoch_val_losses'].append(epoch_val_losses)

    # Load best model and test
    model.load_state_dict(torch.load(fold_save_path))
    model.eval()

    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

    preds, labels_actual, probs = get_predictions(model, test_loader, DEVICE)

    # Macro-average: every class counts equally, regardless of its size
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_actual, preds, average="macro", zero_division=0
    )

    print(f"\nFold {fold + 1} Test Accuracy: {test_acc:.7f}")
    print(f"Fold {fold + 1} Test Precision (macro): {precision:.7f}")
    print(f"Fold {fold + 1} Test Recall (macro):    {recall:.7f}")
    print(f"Fold {fold + 1} Test F1-Score (macro):  {f1:.7f}")

    fold_results['accuracies'].append(test_acc)
    fold_results['precisions'].append(precision)
    fold_results['recalls'].append(recall)
    fold_results['f1_scores'].append(f1)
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
precisions = np.array(fold_results['precisions'])
recalls = np.array(fold_results['recalls'])
f1_scores = np.array(fold_results['f1_scores'])
losses = np.array(fold_results['losses'])
all_preds = np.array(fold_results['all_preds'])
all_labels = np.array(fold_results['all_labels'])

print("\nTest Metrics by Fold (precision, recall and F1 are macro-averaged):")
print(f"  {'Fold':<6} {'Accuracy':<11} {'Precision':<11} {'Recall':<11} {'F1-Score':<11}")
for i in range(len(accuracies)):
    print(f"  {i+1:<6} {accuracies[i]:<11.7f} {precisions[i]:<11.7f} "
          f"{recalls[i]:<11.7f} {f1_scores[i]:<11.7f}")

print("\n" + "="*70)
print("7-FOLD STRATIFIED CROSS-VALIDATION FINAL RESULTS")
print("="*70)

print(f"\nMean Test Accuracy:  {accuracies.mean():.7f}")
print(f"Std Dev:             {accuracies.std():.7f}")
print(f"\nAccuracy Range: [{accuracies.min():.7f}, {accuracies.max():.7f}]")

print(f"\nMean Test Precision (macro): {precisions.mean():.7f} +/- {precisions.std():.7f}")
print(f"Mean Test Recall (macro):    {recalls.mean():.7f} +/- {recalls.std():.7f}")
print(f"Mean Test F1-Score (macro):  {f1_scores.mean():.7f} +/- {f1_scores.std():.7f}")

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
ax_cm.set_title("EfficientNet B0 - 7-Fold Cross-Validation Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix_7fold_efficientnet.png", dpi=200, bbox_inches="tight")
plt.show()
print("\nSaved confusion_matrix_7fold_efficientnet.png")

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
plt.savefig("roc_curves_7fold_by_class.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved roc_curves_7fold_by_class.png")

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
plt.savefig("roc_curve_macro_7fold.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved roc_curve_macro_7fold.png")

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
plt.savefig("validation_progress_7fold_overlapped.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved validation_progress_7fold_overlapped.png")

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
print("GENERATING GRAD-CAM VISUALIZATIONS (from Fold 7 Best Model)")
print("="*70)

model_last = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
in_features = model_last.classifier[1].in_features
model_last.classifier[1] = nn.Linear(in_features, num_classes)
model_last = model_last.to(DEVICE)

# Note: Reload best model from last fold
model_last.load_state_dict(torch.load("best_efficientnet_fold7.pth"))
model_last.eval()
target_layer = model_last.features[-1]

# Create new test loader with augmented data for visualization
test_dataset_aug = datasets.ImageFolder(
    root=ORIGINAL_DATASET_DIR,
    transform=test_transform,
    is_valid_file=include_train_masks
)

test_loader_aug = DataLoader(test_dataset_aug, batch_size=1, shuffle=False)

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

        save_path = f"gradcam_7fold_{class_names[label]}_example.png"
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