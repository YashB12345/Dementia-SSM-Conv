import os
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, ConcatDataset

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import pandas as pd
import random

# =========================================================
# CONFIG
# =========================================================

#ORIGINAL_DATASET_DIR = "/Users/yashbanerjee/Pythonprojects/ReadADNIMAC/1Yr/Axis0/ADNI1YR_N4RBFFN_sagittal_985_pruned"
ORIGINAL_DATASET_DIR = "/Users/yashbanerjee/PythonProjects/ReadADNIMAC/ADNI1yrReor_N4_robust_brainredo_flirt_wmmasked_normal/Axis0"
IMAGE_SIZE = 224
BATCH_SIZE = 32
RANDOM_SEED = 42
N_SPLITS = 7
PCA_COMPONENTS = 300   # features kept after per-fold PCA (fitted on each fold's training set only)

# Grouping key taken from the file name, e.g. 006_S_0547_I7527...
# All images with the same key go to the same fold.
SUBJECT_RE = re.compile(r"(\d{3}_S_\d{4}_I\d{4})")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =========================================================
# TRANSFORMS
# =========================================================

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# LOAD DATASET AND EXTRACT FEATURES
# =========================================================

# Only these slices are used; the ImageFolder below loads just these files.
def include_train_masks(path):
    return (path.endswith("slice088.png") or path.endswith("slice092.png") or path.endswith("slice090.png")
             or path.endswith("slice094.png") 
            or path.endswith("slice100.png") 
            or path.endswith("slice096.png"))


print("Loading dataset...")
full_dataset_1yr = datasets.ImageFolder(
    root=ORIGINAL_DATASET_DIR,
    transform=test_transform,
    is_valid_file=include_train_masks
)
 
#full_dataset_2yr = datasets.ImageFolder(
#    root="/Users/yashbanerjee/Pythonprojects/ReadADNIMAC/2Yr/Axis0/ADNI2YR_N4RBFFN_sagittal_580",
#    transform=test_transform
#)
 
#full_dataset = ConcatDataset([full_dataset_1yr, full_dataset_2yr])
full_dataset = ConcatDataset([full_dataset_1yr])

class_names = full_dataset_1yr.classes
num_classes = len(class_names)

print(f"\nClasses: {class_names}")
print(f"Total samples: {len(full_dataset)}\n")

# Labels straight from ImageFolder (no need to load every image to read its label)
labels = np.array(full_dataset_1yr.targets)

# Group ID per image, used as the grouping key for the folds
subject_ids = []
missing_ids = 0
for path, _ in full_dataset_1yr.samples:
    m = SUBJECT_RE.search(os.path.basename(path))
    if m is None:
        missing_ids += 1
        subject_ids.append("__img__" + path)   # no ID found: its own group
    else:
        subject_ids.append(m.group(1))
if missing_ids:
    print(f"WARNING: {missing_ids}/{len(subject_ids)} file names have no ID matching "
          f"{SUBJECT_RE.pattern}; each is treated as its own group.")
_, groups = np.unique(subject_ids, return_inverse=True)
print(f"{len(np.unique(groups))} groups")


# Extract image features (flatten images)
print("Extracting features from images...")
features_list = []
loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)

for images, _ in loader:
    # Flatten images: (B, 3, 224, 224) to (B, 150528)
    flattened = images.view(images.size(0), -1).cpu().numpy()
    features_list.append(flattened)

X = np.concatenate(features_list, axis=0)
y = labels

print(f"Feature shape: {X.shape}")
print(f"Label shape: {y.shape}\n")

# Display class distribution
print("Class distribution:")
unique, counts = np.unique(y, return_counts=True)
for cls_idx, count in zip(unique, counts):
    print(f"  {class_names[cls_idx]}: {count} samples")

# =========================================================
# SHUFFLE DATA FOR STRATIFICATION
# =========================================================

shuffle_indices = np.random.permutation(len(X))
X_shuffled = X[shuffle_indices]
y_shuffled = y[shuffle_indices]
groups_shuffled = groups[shuffle_indices]

# =========================================================
# MODEL DEFINITIONS
# =========================================================

def get_models():
    """Return dictionary of models to evaluate"""
    return {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(kernel='rbf', C=1.0, gamma='scale'),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    }

# =========================================================
# 7-FOLD STRATIFIED CROSS-VALIDATION
# =========================================================

print("\n" + "="*80)
print("Starting 7-Fold Stratified Group Cross-Validation")
print("="*80 + "\n")

skfold = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

# Storage for results
cv_results = {
    model_name: {
        'accuracies': [],
        'precisions': [],
        'recalls': [],
        'f1_scores': [],
        'all_preds': [],
        'all_labels': []
    }
    for model_name in get_models().keys()
}

for fold, (train_idx, test_idx) in enumerate(skfold.split(shuffle_indices, y_shuffled, groups_shuffled)):
    assert not (set(groups_shuffled[train_idx]) & set(groups_shuffled[test_idx])), \
        "a group appears in both train and test"

    print(f"FOLD {fold + 1}/{N_SPLITS}")
    print("-"*80)

    # Get train and test data for this fold
    X_train, X_test = X_shuffled[train_idx], X_shuffled[test_idx]
    y_train, y_test = y_shuffled[train_idx], y_shuffled[test_idx]

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Reduce to PCA_COMPONENTS features, fitted on this fold's training set only
    pca = PCA(n_components=PCA_COMPONENTS, svd_solver='randomized', random_state=RANDOM_SEED)
    X_train_scaled = pca.fit_transform(X_train_scaled)
    X_test_scaled = pca.transform(X_test_scaled)
    print(f"PCA: {PCA_COMPONENTS} components, "
          f"{pca.explained_variance_ratio_.sum():.1%} of variance kept")

    # Train and evaluate each model
    models = get_models()

    for model_name, model in models.items():

        # Train model
        model.fit(X_train_scaled, y_train)

        # Get predictions
        y_pred = model.predict(X_test_scaled)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # Store results
        cv_results[model_name]['accuracies'].append(accuracy)
        cv_results[model_name]['precisions'].append(precision)
        cv_results[model_name]['recalls'].append(recall)
        cv_results[model_name]['f1_scores'].append(f1)
        cv_results[model_name]['all_preds'].extend(y_pred)
        cv_results[model_name]['all_labels'].extend(y_test)

        print(f"  {model_name:20} Acc: {accuracy:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}, F1: {f1:.4f}")

    print()

# =========================================================
# CROSS-VALIDATION RESULTS SUMMARY
# =========================================================

print("\n" + "="*80)
print("7-FOLD CROSS-VALIDATION RESULTS SUMMARY")
print("="*80 + "\n")

# Create results dataframe
results_data = []

for model_name in cv_results.keys():
    accuracies = np.array(cv_results[model_name]['accuracies'])
    precisions = np.array(cv_results[model_name]['precisions'])
    recalls = np.array(cv_results[model_name]['recalls'])
    f1_scores = np.array(cv_results[model_name]['f1_scores'])

    results_data.append({
        'Model': model_name,
        'Mean Accuracy': f"{accuracies.mean():.7f}",
        'Std Accuracy': f"{accuracies.std():.7f}",
        'Mean Precision': f"{precisions.mean():.7f}",
        'Std Precision': f"{precisions.std():.7f}",
        'Mean Recall': f"{recalls.mean():.7f}",
        'Std Recall': f"{recalls.std():.7f}",
        'Mean F1': f"{f1_scores.mean():.7f}",
        'Std F1': f"{f1_scores.std():.7f}"
    })

results_df = pd.DataFrame(results_data)
print(results_df.to_string(index=False))

# =========================================================
# PER-FOLD ACCURACY COMPARISON
# =========================================================

print("\n" + "="*80)
print("Per-Fold Test Accuracy Comparison")
print("="*80 + "\n")

fold_data = []
for fold_num in range(N_SPLITS):
    fold_dict = {'Fold': fold_num + 1}
    for model_name in cv_results.keys():
        fold_dict[model_name] = f"{cv_results[model_name]['accuracies'][fold_num]:.7f}"
    fold_data.append(fold_dict)

fold_df = pd.DataFrame(fold_data)
print(fold_df.to_string(index=False))

# =========================================================
# DETAILED CLASSIFICATION REPORTS
# =========================================================

print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORTS (Aggregate Across All Folds)")
print("="*80 + "\n")

for model_name in cv_results.keys():
    print(f"\n{model_name}")
    print("-"*80)

    all_preds = np.array(cv_results[model_name]['all_preds'])
    all_labels = np.array(cv_results[model_name]['all_labels'])

    print(classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4
    ))

# =========================================================
# CONFUSION MATRICES
# =========================================================

print("\n" + "="*80)
print("CONFUSION MATRICES (Aggregate Across All Folds)")
print("="*80 + "\n")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for idx, model_name in enumerate(cv_results.keys()):

    all_preds = np.array(cv_results[model_name]['all_preds'])
    all_labels = np.array(cv_results[model_name]['all_labels'])

    cm_array = confusion_matrix(all_labels, all_preds)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_array,
        display_labels=class_names
    )

    disp.plot(ax=axes[idx], cmap="Blues", colorbar=True, values_format="d")
    axes[idx].set_title(f"{model_name} - Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrices_comparison.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved confusion_matrices_comparison.png")

# =========================================================
# ACCURACY COMPARISON VISUALIZATION
# =========================================================

fig, ax = plt.subplots(figsize=(10, 6))

model_names = list(cv_results.keys())
means = [np.array(cv_results[m]['accuracies']).mean() for m in model_names]
stds = [np.array(cv_results[m]['accuracies']).std() for m in model_names]

x_pos = np.arange(len(model_names))
ax.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.7, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])

ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('7-Fold Cross-Validation Accuracy Comparison', fontsize=14)
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names)
ax.set_ylim([0.7, 1.0])

for i, (mean, std) in enumerate(zip(means, stds)):
    ax.text(i, mean + std + 0.01, f'{mean:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=200, bbox_inches="tight")
plt.show()
print("Saved accuracy_comparison.png")

# =========================================================
# BEST MODEL SUMMARY
# =========================================================

print("\n" + "="*80)
print("BEST MODEL SUMMARY")
print("="*80 + "\n")

best_model = max(
    cv_results.keys(),
    key=lambda m: np.array(cv_results[m]['accuracies']).mean()
)

best_accuracies = np.array(cv_results[best_model]['accuracies'])

print(f"Best Model: {best_model}")
print(f"Mean Accuracy: {best_accuracies.mean():.7f}")
print(f"Std Dev: {best_accuracies.std():.7f}")
print(f"Accuracy Range: [{best_accuracies.min():.7f}, {best_accuracies.max():.7f}]")

print(f"\nAccuracy by Fold:")
for fold_num, acc in enumerate(best_accuracies):
    print(f"  Fold {fold_num + 1}: {acc:.7f}")

# =========================================================
# MODEL COMPARISON SUMMARY
# =========================================================

print("\n" + "="*80)
print("MODEL RANKING BY MEAN ACCURACY")
print("="*80 + "\n")

ranking = sorted(
    [(name, np.array(cv_results[name]['accuracies']).mean()) for name in cv_results.keys()],
    key=lambda x: x[1],
    reverse=True
)

for rank, (name, acc) in enumerate(ranking, 1):
    print(f"{rank}. {name:20} {acc:.7f}")

print("\n" + "="*80)
print("Finished 7-Fold Stratified Cross-Validation Analysis")
print("="*80)

# =========================================================
# COMPLETE METRICS SUMMARY TABLE
# =========================================================

print("\n" + "="*100)
print("COMPLETE METRICS SUMMARY: Mean and Standard Deviation")
print("="*100 + "\n")

# Create comprehensive results table
summary_data = []

for model_name in cv_results.keys():
    accuracies = np.array(cv_results[model_name]['accuracies'])
    precisions = np.array(cv_results[model_name]['precisions'])
    recalls = np.array(cv_results[model_name]['recalls'])
    f1_scores = np.array(cv_results[model_name]['f1_scores'])
    
    summary_data.append({
        'Model': model_name,
        'Mean Accuracy': f"{accuracies.mean():.7f}",
        'Std Accuracy': f"{accuracies.std():.7f}",
        'Mean Precision': f"{precisions.mean():.7f}",
        'Std Precision': f"{precisions.std():.7f}",
        'Mean Recall': f"{recalls.mean():.7f}",
        'Std Recall': f"{recalls.std():.7f}",
        'Mean F1': f"{f1_scores.mean():.7f}",
        'Std F1': f"{f1_scores.std():.7f}"
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

# Save to CSV
csv_filename = "model_metrics_summary.csv"
summary_df.to_csv(csv_filename, index=False)
print(f"\nSaved to {csv_filename}\n")

# Also print in a more compact format for easy reading
print("\n" + "="*100)
print("COMPACT SUMMARY")
print("="*100 + "\n")

for model_name in cv_results.keys():
    accuracies = np.array(cv_results[model_name]['accuracies'])
    precisions = np.array(cv_results[model_name]['precisions'])
    recalls = np.array(cv_results[model_name]['recalls'])
    f1_scores = np.array(cv_results[model_name]['f1_scores'])
    
    print(f"{model_name}:")
    print(f"  Accuracy:  {accuracies.mean():.4f} ± {accuracies.std():.4f}")
    print(f"  Precision: {precisions.mean():.4f} ± {precisions.std():.4f}")
    print(f"  Recall:    {recalls.mean():.4f} ± {recalls.std():.4f}")
    print(f"  F1-Score:  {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
    print()