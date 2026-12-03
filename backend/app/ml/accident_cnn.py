"""Accident Scene Classification CNN (ResNet18 Transfer Learning: Accident vs Non_Accident)."""

import io
import os
import time
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageFile
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import ResNet18_Weights, resnet18
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from .evaluator import evaluate_predictions

ImageFile.LOAD_TRUNCATED_IMAGES = True

ACCIDENT_CLASSES = ["Accident", "Non_Accident"]

accident_train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=8),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

accident_eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_accident_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


class AccidentSceneDataset(Dataset):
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


def collect_accident_images(image_root: str) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    for label_idx, cls_name in enumerate(ACCIDENT_CLASSES):
        cls_dir = os.path.join(image_root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                samples.append((os.path.join(cls_dir, fname), label_idx))
    return samples


def get_accident_image_splits(image_root: str, random_seed: int = 42):
    samples = collect_accident_images(image_root)
    if len(samples) < 20:
        raise ValueError("Insufficient accident scene images for training.")
    labels = [s[1] for s in samples]
    train_s, temp_s, _, temp_y = train_test_split(
        samples, labels, test_size=0.30, random_state=random_seed, stratify=labels
    )
    val_s, test_s = train_test_split(
        temp_s, test_size=0.67, random_state=random_seed, stratify=temp_y
    )
    return train_s, val_s, test_s


def train_accident_scene_cnn(
    image_root: str,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 0.0003,
    random_seed: int = 42,
) -> dict:
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    t0 = time.perf_counter()

    train_s, val_s, test_s = get_accident_image_splits(image_root, random_seed=random_seed)
    train_loader = DataLoader(AccidentSceneDataset(train_s, accident_train_transforms), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(AccidentSceneDataset(val_s, accident_eval_transforms), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(AccidentSceneDataset(test_s, accident_eval_transforms), batch_size=batch_size, shuffle=False)

    model = build_accident_resnet18(num_classes=len(ACCIDENT_CLASSES), pretrained=True)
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
        np.array(test_trues), np.array(test_preds), class_names=ACCIDENT_CLASSES
    )
    test_metrics["best_val_accuracy"] = round(best_val_acc, 4)
    test_metrics["split_counts"] = {"train": len(train_s), "val": len(val_s), "test": len(test_s)}

    buf = io.BytesIO()
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ACCIDENT_CLASSES,
        "target_layer": "layer4[-1]",
        "metrics": test_metrics,
    }, buf)

    return {
        "artifact_bytes": buf.getvalue(),
        "metrics": test_metrics,
        "epoch_history": epoch_history,
        "duration_sec": round(time.perf_counter() - t0, 3),
    }
