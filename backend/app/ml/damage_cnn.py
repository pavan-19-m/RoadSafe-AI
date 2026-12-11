"""Single ResNet18 classifier for visible damage across vehicle types."""

import io
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .accident_cnn import accident_eval_transforms, accident_train_transforms, build_accident_resnet18
from .damage_archive import DAMAGE_CLASSES, decode_image
from .evaluator import evaluate_predictions


class DamageDataset(Dataset):
    def __init__(self, archive, samples, transform):
        self.archive = archive
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, label = self.samples[index]
        return self.transform(decode_image(self.archive.read(name))), label


def train_damage(content, train, validation, epochs, seed, cancelled, progress, initialization=None, *, batch_size=16, learning_rate=0.0001, patience=5, fine_tune=False):
    torch.manual_seed(seed)
    model = build_accident_resnet18(3, pretrained=initialization is None)
    if initialization is not None:
        state = {key: value for key, value in initialization.items() if not key.startswith("fc.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if set(missing) != {"fc.1.weight", "fc.1.bias"} or unexpected:
            raise ValueError("Existing accident backbone is incompatible")
    model.requires_grad_(False)
    if fine_tune:
        model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW((value for value in model.parameters() if value.requires_grad), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_score, stale = -1.0, 0
    with ZipFile(io.BytesIO(content)) as archive:
        training = DataLoader(DamageDataset(archive, train, accident_train_transforms), batch_size=batch_size, shuffle=True)
        evaluation = DataLoader(DamageDataset(archive, validation, accident_eval_transforms), batch_size=batch_size)
        for epoch in range(epochs):
            model.eval()
            model.fc.train()
            if fine_tune:
                model.layer4.train()
            loss_sum = 0.0
            for images, labels in training:
                if cancelled():
                    return None
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
            model.eval()
            actual, predicted = [], []
            validation_loss = 0.0
            with torch.no_grad():
                for images, labels in evaluation:
                    actual.extend(labels.tolist())
                    logits = model(images)
                    validation_loss += criterion(logits, labels).item() * len(labels)
                    predicted.extend(logits.argmax(dim=1).tolist())
            metrics = evaluate_predictions(np.array(actual), np.array(predicted), class_names=DAMAGE_CLASSES)
            progress((epoch + 1) / epochs, {"epoch": epoch + 1, "train_loss": loss_sum / len(train),
                                             "val_loss": validation_loss / len(validation), "val_macro_f1": metrics["macro_f1"]})
            if metrics["macro_f1"] > best_score:
                best_score, stale = metrics["macro_f1"], 0
                best_metrics = metrics
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state)
    return {"state_dict": model.state_dict(), "class_names": DAMAGE_CLASSES,
            "preprocessing": "resnet18-imagenet-224-v1"}, best_metrics
