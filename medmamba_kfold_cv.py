"""Subject-grouped stratified k-fold cross-validation for MedMamba.

Fixes relative to the earlier Kaggle notebook:
  * Folds are split by ADNI subject (e.g. 006_S_0547), so no patient has scans
    in both training and test (or training and validation).
  * One model + optimizer per fold; the checkpoint is chosen by *validation
    loss* (the notebook reported best training loss as "validation loss" and
    saved on "val acc up OR train loss down", i.e. nearly every epoch).
  * Validation is 15% of the fold's training subjects (was a random 30% of
    images, which left only 56% of the data for training).
  * Random augmentation on training images only, ImageNet normalisation
    (needed by the pretrained EfficientNet stem), AdamW + warmup/cosine LR,
    label smoothing, stochastic depth, early stopping.
  * The confusion matrix and report are built from every fold's out-of-fold
    test predictions (the notebook scored the fold-1 model on fold 5's test
    set, whose images fold 1 had partly trained on).

Example (Kaggle):
  python medmamba_kfold_cv.py --data /kaggle/input/datasets/rajab23456/adni-n4betredoffn-axis0-2179
  python medmamba_kfold_cv.py --data ... --stem patch        # same folds, original stem
"""
import argparse
import copy
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from MedMamba import VSSM

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SUBJECT_RE = re.compile(r"(\d{3}_S_\d{4})")   # ADNI PTID, e.g. 006_S_0547


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="ImageFolder root (one sub-folder per class)")
    p.add_argument("--out", default="./kfold_out", help="where checkpoints, CSVs and plots go")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.15, help="share of each fold's training subjects used for validation")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12, help="stop after this many epochs without a lower val loss (0 = off)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stem", choices=["effnet", "patch"], default="effnet")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--stem-lr", type=float, default=1e-5, help="LR for the pretrained EfficientNet stem layers")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--depths", type=int, nargs=4, default=[2, 2, 4, 2])
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--tta", action="store_true", help="average predictions over the image and its mirror at val/test")
    p.add_argument("--no-group", action="store_true", help="split by image instead of subject (leaky; for comparison only)")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=0, help="debug: use only this many images (0 = all)")
    return p.parse_args()


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(augment):
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    eval_tf = transforms.Compose([transforms.CenterCrop(224)] + norm)
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ] + norm)
    return train_tf, eval_tf


def subject_groups(samples, no_group):
    if no_group:
        return np.arange(len(samples))
    ids, missing = [], 0
    for path, _ in samples:
        m = SUBJECT_RE.search(os.path.basename(path))
        if m is None:
            missing += 1
            ids.append("__img__" + path)      # own group: can't be matched to a subject
        else:
            ids.append(m.group(1))
    if missing:
        print(f"WARNING: {missing}/{len(samples)} file names have no ADNI subject ID (###_S_####); "
              f"each of those is treated as its own subject.")
    _, groups = np.unique(ids, return_inverse=True)
    return groups


def lr_lambda(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


@torch.no_grad()
def evaluate(net, loader, device, tta):
    net.eval()
    probs, ys = [], []
    for images, labels in loader:
        images = images.to(device)
        p = F.softmax(net(images), dim=1)
        if tta:
            p = (p + F.softmax(net(torch.flip(images, dims=[3])), dim=1)) / 2
        probs.append(p.float().cpu())
        ys.append(labels)
    probs, ys = torch.cat(probs), torch.cat(ys)
    loss = F.nll_loss(torch.log(probs.clamp_min(1e-8)), ys).item()
    acc = (probs.argmax(1) == ys).float().mean().item()
    return loss, acc, probs.numpy(), ys.numpy()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    print(f"device: {device} | stem: {args.stem} | args: {vars(args)}")

    train_tf, eval_tf = build_transforms(not args.no_augment)
    is_png = lambda p: p.lower().endswith(".png")
    # Two views of the same files: random augmentation for training, none for val/test.
    ds_train = datasets.ImageFolder(args.data, transform=train_tf, is_valid_file=is_png)
    ds_eval = datasets.ImageFolder(args.data, transform=eval_tf, is_valid_file=is_png)
    class_names = ds_eval.classes
    with open(os.path.join(args.out, "class_indices.json"), "w") as f:
        json.dump({i: c for i, c in enumerate(class_names)}, f, indent=4)

    samples = ds_eval.samples
    labels = np.array(ds_eval.targets)          # no need to load every image for its label
    all_idx = np.arange(len(samples))
    if args.max_images:
        rng = np.random.RandomState(args.seed)
        all_idx = np.sort(rng.choice(all_idx, size=min(args.max_images, len(all_idx)), replace=False))
    groups = subject_groups(samples, args.no_group)

    sub_labels, sub_groups = labels[all_idx], groups[all_idx]
    print(f"{len(all_idx)} images, {len(np.unique(sub_groups))} subjects, classes: "
          + ", ".join(f"{c}={int((sub_labels == i).sum())}" for i, c in enumerate(class_names)))

    outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    inner_splits = max(2, round(1 / args.val_frac))

    oof_probs = np.zeros((len(all_idx), len(class_names)), dtype=np.float32)
    oof_fold = np.full(len(all_idx), -1)
    rows = []

    for fold, (trval_pos, test_pos) in enumerate(outer.split(all_idx, sub_labels, sub_groups)):
        t0 = time.time()
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=args.seed + fold)
        tr_rel, va_rel = next(inner.split(trval_pos, sub_labels[trval_pos], sub_groups[trval_pos]))
        tr_pos, va_pos = trval_pos[tr_rel], trval_pos[va_rel]

        g_tr, g_va, g_te = (set(sub_groups[p]) for p in (tr_pos, va_pos, test_pos))
        assert not (g_tr & g_te) and not (g_va & g_te) and not (g_tr & g_va), "subject overlap between splits"

        print(f"\n{'=' * 60}\nFOLD {fold + 1}/{args.folds}: train {len(tr_pos)} | val {len(va_pos)} | "
              f"test {len(test_pos)} images ({len(g_tr)}/{len(g_va)}/{len(g_te)} subjects)\n{'=' * 60}")

        loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                         pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
        train_loader = DataLoader(Subset(ds_train, all_idx[tr_pos]), shuffle=True, drop_last=True, **loader_kw)
        val_loader = DataLoader(Subset(ds_eval, all_idx[va_pos]), shuffle=False, **loader_kw)
        test_loader = DataLoader(Subset(ds_eval, all_idx[test_pos]), shuffle=False, **loader_kw)

        torch.manual_seed(args.seed + fold)
        net = VSSM(num_classes=len(class_names), depths=args.depths, stem=args.stem,
                   drop_path_rate=args.drop_path).to(device)
        if fold == 0:
            print(f"parameters: {sum(p.numel() for p in net.parameters()):,}")
        optimizer = torch.optim.AdamW(net.param_groups(lr=args.lr, stem_lr=args.stem_lr),
                                      weight_decay=args.weight_decay)
        total_steps = args.epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda(total_steps, max(1, int(args.warmup_frac * total_steps))))
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        best = {"val_loss": float("inf"), "epoch": -1, "state": None, "val_acc": 0.0}
        for epoch in range(args.epochs):
            net.train()
            run_loss, run_ok, n = 0.0, 0, 0
            for images, y in tqdm(train_loader, file=sys.stdout, leave=False,
                                  desc=f"fold {fold + 1} epoch {epoch + 1}"):
                images, y = images.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = net(images)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                scheduler.step()
                run_loss += loss.item() * len(y)
                run_ok += (out.argmax(1) == y).sum().item()
                n += len(y)

            val_loss, val_acc, _, _ = evaluate(net, val_loader, device, args.tta)
            improved = val_loss < best["val_loss"]
            if improved:
                best.update(val_loss=val_loss, val_acc=val_acc, epoch=epoch,
                            state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
            print(f"[fold {fold + 1} epoch {epoch + 1:3d}] train loss {run_loss / n:.4f} acc {run_ok / n:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f}{'  *' if improved else ''}")
            if args.patience and epoch - best["epoch"] >= args.patience:
                print(f"early stop: no val-loss improvement for {args.patience} epochs")
                break

        net.load_state_dict(best["state"])
        ckpt = os.path.join(args.out, f"medmamba_{args.stem}_fold{fold + 1}.pth")
        torch.save(best["state"], ckpt)

        test_loss, test_acc, probs, ys = evaluate(net, test_loader, device, args.tta)
        preds = probs.argmax(1)
        oof_probs[test_pos] = probs
        oof_fold[test_pos] = fold
        rows.append({
            "fold": fold + 1, "best_epoch": best["epoch"] + 1,
            "val_loss": best["val_loss"], "val_acc": best["val_acc"],
            "test_loss": test_loss, "test_acc": test_acc,
            "test_bal_acc": balanced_accuracy_score(ys, preds),
            "test_macro_f1": f1_score(ys, preds, average="macro"),
            "misclassified": int((preds != ys).sum()), "n_test": len(ys),
            "minutes": (time.time() - t0) / 60,
        })
        r = rows[-1]
        print(f"FOLD {fold + 1} TEST: acc {r['test_acc']:.4f} | balanced acc {r['test_bal_acc']:.4f} | "
              f"macro F1 {r['test_macro_f1']:.4f} | misclassified {r['misclassified']}/{r['n_test']} "
              f"(best epoch {r['best_epoch']}, val loss {r['val_loss']:.4f})")

        del net, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- summary -------------------------------------------------------------
    import csv
    with open(os.path.join(args.out, f"cv_folds_{args.stem}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    y_all = sub_labels
    p_all = oof_probs.argmax(1)
    with open(os.path.join(args.out, f"oof_predictions_{args.stem}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "pred", "fold"] + [f"p_{c}" for c in class_names])
        for k, i in enumerate(all_idx):
            w.writerow([samples[i][0], class_names[y_all[k]], class_names[p_all[k]], oof_fold[k] + 1]
                       + [f"{v:.5f}" for v in oof_probs[k]])

    print(f"\n{'=' * 60}\nCROSS-VALIDATION SUMMARY ({args.folds}-fold, "
          f"{'image' if args.no_group else 'subject'}-grouped, stem={args.stem})\n{'=' * 60}")
    cols = ["fold", "best_epoch", "val_loss", "test_acc", "test_bal_acc", "test_macro_f1", "misclassified", "n_test"]
    print("  ".join(f"{c:>13s}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:13.4f}" if isinstance(r[c], float) else f"{r[c]:13d}" for c in cols))
    for col, name in [("test_acc", "Test accuracy"), ("test_bal_acc", "Balanced accuracy"),
                      ("test_macro_f1", "Macro F1"), ("val_loss", "Best val loss")]:
        v = np.array([r[col] for r in rows])
        print(f"{name:18s}: {v.mean():.4f} +/- {v.std(ddof=1) if len(v) > 1 else 0.0:.4f}")

    print("\nOut-of-fold classification report (all test predictions pooled):")
    print(classification_report(y_all, p_all, target_names=class_names, digits=4))
    cm = confusion_matrix(y_all, p_all)
    print("Confusion matrix (rows = true, cols = predicted):", class_names)
    print(cm)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
        plt.title(f"Out-of-fold confusion matrix ({args.folds} folds, stem={args.stem})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"confusion_matrix_{args.stem}.png"), dpi=150)
    except Exception as e:  # plotting is optional
        print(f"(confusion matrix plot skipped: {e})")


if __name__ == "__main__":
    main()
