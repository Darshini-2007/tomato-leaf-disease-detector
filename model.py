"""Lightweight CNN architecture and shared OpenCV preprocessing for 10-class Tomato Leaf Disease Detection."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

IMG_SIZE = 160
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def format_class_name(folder_name: str) -> str:
    """Format an original dataset folder name into a clean display label."""
    return " ".join(part.capitalize() if part.islower() else part for part in folder_name.split("_"))


def preprocess_rgb_array(rgb_image: np.ndarray, img_size: int = IMG_SIZE) -> torch.Tensor:
    """Resize an RGB uint8 image to (img_size, img_size), scale to [0, 1], normalize, and return CHW tensor."""
    resized = cv2.resize(rgb_image, (img_size, img_size), interpolation=cv2.INTER_AREA)
    normalized = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(chw)


def load_image_rgb(image_path: str) -> np.ndarray:
    """Load an image from disk with OpenCV and convert BGR -> RGB."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_image_bytes_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes with OpenCV and convert BGR -> RGB."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode uploaded image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class TomatoLeafCNN(nn.Module):
    """Lightweight convolutional neural network for multi-class tomato leaf classification."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
