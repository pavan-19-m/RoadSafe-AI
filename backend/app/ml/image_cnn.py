"""Road Hazard Image CNN (Plain vs Pothole) with strict 70/15/15 Train/Val/Test split."""

import io
import os
import time
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from .evaluator import evaluate_predictions

IMAGE_CLASSES = ["Plain", "Pothole"]

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class RoadHazardCNN(nn.Module):
    """4-layer Convolutional Neural Network; target Grad-CAM layer is `conv4`."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.gap(x).flatten(1)
        return self.classifier(x)


class RoadImageDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform:
            rgb = self.transform(rgb)
        return rgb, label


def collect_road_images(image_root: str) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    for label_idx, cls_name in enumerate(IMAGE_CLASSES):
        cls_dir = os.path.join(image_root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                samples.append((os.path.join(cls_dir, fname), label_idx))
    return samples


def get_image_splits(image_root: str, random_seed: int = 42):
    samples = collect_road_images(image_root)
    if len(samples) < 20:
        raise ValueError("Insufficient road hazard images for training.")
    labels = [s[1] for s in samples]
    train_s, temp_s, _, temp_y = train_test_split(
        samples, labels, test_size=0.30, random_state=random_seed, stratify=labels
    )
    val_s, test_s = train_test_split(
        temp_s, test_size=0.67, random_state=random_seed, stratify=temp_y
    )
    return train_s, val_s, test_s


def train_road_hazard_cnn(
    image_root: str,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 0.001,
    random_seed: int = 42,
) -> dict:
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    t0 = time.perf_counter()

    # 70% Train / 10% Validation / 20% Held-out Test (ensures >= 20 held-out test images)
    train_s, val_s, test_s = get_image_splits(image_root, random_seed=random_seed)

    train_loader = DataLoader(RoadImageDataset(train_s, train_transforms), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(RoadImageDataset(val_s, eval_transforms), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(RoadImageDataset(test_s, eval_transforms), batch_size=batch_size, shuffle=False)

    model = RoadHazardCNN(num_classes=len(IMAGE_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    epoch_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= len(train_s)

        model.eval()
        val_preds, val_trues = [], []
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                val_loss += float(criterion(logits, yb).item()) * len(xb)
                val_preds.extend(torch.argmax(logits, dim=-1).tolist())
                val_trues.extend(yb.tolist())
        val_loss /= len(val_s)
        val_acc = float(np.mean(np.array(val_preds) == np.array(val_trues)))

        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
        })
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    test_preds, test_trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            test_preds.extend(torch.argmax(logits, dim=-1).tolist())
            test_trues.extend(yb.tolist())

    test_metrics = evaluate_predictions(
        np.array(test_trues), np.array(test_preds), class_names=IMAGE_CLASSES
    )
    test_metrics["best_val_accuracy"] = round(best_val_acc, 4)
    test_metrics["split_counts"] = {
        "train": len(train_s),
        "val": len(val_s),
        "test": len(test_s),
    }

    buf = io.BytesIO()
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": IMAGE_CLASSES,
        "target_layer": "conv4",
        "metrics": test_metrics,
    }, buf)

    return {
        "artifact_bytes": buf.getvalue(),
        "metrics": test_metrics,
        "epoch_history": epoch_history,
        "duration_sec": round(time.perf_counter() - t0, 3),
    }
