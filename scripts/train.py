"""Train the lightweight TomatoLeafCNN across all detected class folders in data/
using an 80/20 stratified train/test split and evaluate on the held-out test set.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import (  # noqa: E402
    IMG_SIZE,
    TomatoLeafCNN,
    format_class_name,
    load_image_rgb,
    preprocess_rgb_array,
)

SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 45
PATIENCE = 8
VAL_RATIO = 0.15
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_dataset(
    data_dir: Path,
) -> tuple[list[Path], list[int], list[str], dict[str, str], dict[str, int]]:
    """Automatically detect all class subdirectories in data/ without modifying original files."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted((d for d in data_dir.iterdir() if d.is_dir()), key=lambda p: p.name.lower())
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {data_dir}")

    samples: list[Path] = []
    labels: list[int] = []
    class_names: list[str] = []
    display_names: dict[str, str] = {}
    class_counts: dict[str, int] = {}
    empty_dirs: list[str] = []

    for d in class_dirs:
        img_paths = sorted(
            p for p in d.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not img_paths:
            empty_dirs.append(d.name)
            continue

        valid_paths = []
        invalid_count = 0
        for p in img_paths:
            if cv2.imread(str(p), cv2.IMREAD_COLOR) is None:
                invalid_count += 1
            else:
                valid_paths.append(p)

        if invalid_count:
            print(f"Warning: {d.name} has {invalid_count} unreadable image(s); skipped.")
        if not valid_paths:
            empty_dirs.append(d.name)
            continue

        cls_idx = len(class_names)
        class_names.append(d.name)
        display_names[d.name] = format_class_name(d.name)
        class_counts[d.name] = len(valid_paths)
        for p in valid_paths:
            samples.append(p)
            labels.append(cls_idx)

    if empty_dirs:
        raise RuntimeError("Empty class folder(s) detected: " + ", ".join(empty_dirs))
    if len(class_names) < 2:
        raise RuntimeError(f"Need at least 2 classes to train, found {len(class_names)}.")

    return samples, labels, class_names, display_names, class_counts


class TomatoLeafDataset(Dataset):
    """PyTorch Dataset using shared OpenCV 160x160 preprocessing."""

    def __init__(self, paths: list[Path], labels: list[int], augment: bool = False) -> None:
        self.paths = paths
        self.labels = labels
        self.augment = augment
        self.tensor_aug = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=15),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rgb = load_image_rgb(str(self.paths[idx]))
        tensor = preprocess_rgb_array(rgb, IMG_SIZE)
        if self.augment:
            tensor = self.tensor_aug(tensor)
        return tensor, self.labels[idx]


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            preds = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    return avg_loss, acc, y_true, y_pred


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    out_path: Path,
) -> None:
    n = len(labels)
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(n)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"{n} x {n} Confusion Matrix (Held-Out Test Set)", fontsize=13)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate() -> None:
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    paths, labels, class_names, display_names, class_counts = discover_dataset(DATA_DIR)
    display_labels = [display_names[c] for c in class_names]
    print(f"Detected {len(class_names)} classes ({len(paths)} total images):")
    for cls_name in class_names:
        print(f"  - {cls_name} ({display_names[cls_name]}): {class_counts[cls_name]}")

    # Stratified 80% train / 20% test split without touching original files
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=SEED,
    )

    # Internal validation split from train_paths so held-out test set remains strictly unseen
    tr_paths, val_paths, tr_labels, val_labels = train_test_split(
        train_paths,
        train_labels,
        test_size=VAL_RATIO,
        stratify=train_labels,
        random_state=SEED,
    )

    train_ds = TomatoLeafDataset(tr_paths, tr_labels, augment=True)
    val_ds = TomatoLeafDataset(val_paths, val_labels, augment=False)
    test_ds = TomatoLeafDataset(test_paths, test_labels, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | Split -> train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )

    model = TomatoLeafCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss - 1e-3:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch}; restoring epoch {best_epoch}.")
                break

    model.load_state_dict(best_weights)

    test_loss, test_acc, y_true, y_pred = evaluate_loader(model, test_loader, criterion, device)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_text = classification_report(
        y_true, y_pred, target_names=display_labels, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=display_labels, output_dict=True, zero_division=0
    )

    print(f"\n=== Held-Out Test Evaluation ({len(test_ds)} images) ===")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"\n{len(class_names)}x{len(class_names)} Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report_text)

    checkpoint = {
        "model_state_dict": best_weights,
        "class_names": class_names,
        "display_names": display_names,
        "img_size": IMG_SIZE,
    }
    model_path = MODELS_DIR / "tomato_cnn.pth"
    torch.save(checkpoint, model_path)

    cm_path = MODELS_DIR / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, display_labels, cm_path)

    metrics = {
        "architecture": f"TomatoLeafCNN ({len(class_names)}-class CNN, 160x160 RGB)",
        "device": str(device),
        "num_classes": len(class_names),
        "class_names": class_names,
        "display_labels": display_labels,
        "class_counts": class_counts,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "best_epoch": best_epoch,
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved model to {model_path}")
    print(f"Saved confusion matrix to {cm_path}")
    print(f"Saved metrics to {MODELS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    train_and_evaluate()
