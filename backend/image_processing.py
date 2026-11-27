"""
Road Image Dataset Preprocessing, Data Augmentation, and CNN Training Pipeline.
"""

import os
import glob
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from .models.image_cnn import RoadHazardCNN

IMAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

CLASS_NAMES = ["Plain", "Pothole"]
CLASS_TO_IDX = {"Plain": 0, "Pothole": 1}

# Transforms
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class RoadImageDataset(Dataset):
    def __init__(self, file_paths: list, labels: list, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def collect_image_dataset(base_dir: str = None) -> tuple[list, list]:
    if base_dir is None:
        base_dir = IMAGE_DIR

    file_paths = []
    labels = []

    for cls_name, cls_idx in CLASS_TO_IDX.items():
        pattern = os.path.join(base_dir, "**", cls_name, "*.*")
        found = [f for f in glob.glob(pattern, recursive=True) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for f in found:
            try:
                with Image.open(f) as img:
                    img.convert("RGB")
                file_paths.append(f)
                labels.append(cls_idx)
            except Exception:
                continue

    return file_paths, labels


def train_image_cnn(epochs: int = 10, batch_size: int = 16, lr: float = 0.001) -> dict:
    """
    Trains the RoadHazardCNN on the road surface dataset.
    Saves model checkpoint to saved_models/road_hazard_cnn.pt.
    """
    files, labels = collect_image_dataset()
    if len(files) < 10:
        raise ValueError("Insufficient road surface images found in data/images.")

    # Stratified train/val split (80% train, 20% val)
    from sklearn.model_selection import train_test_split
    train_files, val_files, train_lbls, val_lbls = train_test_split(
        files, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_ds = RoadImageDataset(train_files, train_lbls, transform=train_transforms)
    val_ds = RoadImageDataset(val_files, val_lbls, transform=eval_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = RoadHazardCNN(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = 0.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0

        for imgs, lbls in train_loader:
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(lbls)
            preds = torch.argmax(outputs, dim=-1)
            train_correct += (preds == lbls).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for imgs, lbls in val_loader:
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                val_loss += loss.item() * len(lbls)
                preds = torch.argmax(outputs, dim=-1)
                val_correct += (preds == lbls).sum().item()

        train_acc = train_correct / len(train_files)
        val_acc = val_correct / len(val_files)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss / len(train_files), 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss / len(val_files), 4),
            "val_acc": round(val_acc, 4)
        })

    # Save checkpoint
    save_path = os.path.join(MODEL_DIR, "road_hazard_cnn.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "history": history,
        "final_val_acc": history[-1]["val_acc"]
    }, save_path)

    return {
        "final_accuracy": history[-1]["val_acc"],
        "history": history,
        "total_images": len(files),
        "train_samples": len(train_files),
        "val_samples": len(val_files)
    }


def load_image_cnn():
    save_path = os.path.join(MODEL_DIR, "road_hazard_cnn.pt")
    if not os.path.exists(save_path):
        raise FileNotFoundError("Trained RoadHazardCNN checkpoint not found. Please train the CNN model first.")

    checkpoint = torch.load(save_path, map_location="cpu", weights_only=False)
    model = RoadHazardCNN(num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
