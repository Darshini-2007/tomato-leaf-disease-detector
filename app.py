"""Streamlit application for 10-class Tomato Leaf Disease Detection."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from model import (
    IMG_SIZE,
    TomatoLeafCNN,
    decode_image_bytes_rgb,
    format_class_name,
    preprocess_rgb_array,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "tomato_cnn.pth"
METRICS_PATH = MODELS_DIR / "metrics.json"
CM_PATH = MODELS_DIR / "confusion_matrix.png"

st.set_page_config(
    page_title="Tomato Leaf Disease Detector",
    page_icon="🍅",
    layout="centered",
)


@st.cache_resource
def load_trained_model(model_path: Path):
    if not model_path.exists():
        return None
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    class_names: list[str] = checkpoint["class_names"]
    display_names: dict[str, str] = checkpoint.get(
        "display_names",
        {c: format_class_name(c) for c in class_names},
    )
    img_size: int = int(checkpoint.get("img_size", IMG_SIZE))

    model = TomatoLeafCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, display_names, img_size


@st.cache_data
def load_metrics(metrics_path: Path) -> dict | None:
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def render_confusion_matrix(cm: np.ndarray, labels: list[str]) -> plt.Figure:
    n = len(labels)
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{n} x {n} Confusion Matrix (Test Set)")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    return fig


def main() -> None:
    st.title("Tomato Leaf Disease Detector")

    if not DATA_DIR.exists():
        st.error(f"Dataset directory is unavailable at `{DATA_DIR}`.")
        return

    bundle = load_trained_model(MODEL_PATH)
    metrics = load_metrics(METRICS_PATH)

    if bundle is None or metrics is None:
        st.error(
            "Trained model or evaluation metrics are unavailable. "
            "Run `python scripts/train.py` first."
        )
        return

    model, class_names, display_names, img_size = bundle

    uploaded_file = st.file_uploader(
        "Upload a tomato leaf image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        try:
            rgb_image = decode_image_bytes_rgb(file_bytes)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.image(rgb_image, caption="Uploaded Leaf Image", width="stretch")

        if st.button("Predict", type="primary"):
            tensor = preprocess_rgb_array(rgb_image, img_size=img_size).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

            pred_idx = int(np.argmax(probs))
            pred_key = class_names[pred_idx]
            pred_label = display_names.get(pred_key, pred_key)
            confidence = float(probs[pred_idx] * 100.0)

            st.success(f"Predicted Disease: **{pred_label}**")
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

    st.divider()
    st.metric("Overall Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")

    if CM_PATH.exists():
        st.image(str(CM_PATH), width="stretch")
    else:
        cm = np.array(metrics["confusion_matrix"], dtype=int)
        labels = metrics["display_labels"]
        fig = render_confusion_matrix(cm, labels)
        st.pyplot(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
