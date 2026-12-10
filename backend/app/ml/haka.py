"""Model 4: Hybrid Attention-KAN-Autoencoder (HAKA) Architecture."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .autoencoder import Autoencoder
from .attention import LatentFeatureAttention
from .kan import KANLinear


class HAKAModel(nn.Module):
    """
    Input -> Autoencoder Encoder -> Latent z -> LatentFeatureAttention -> KANLinear layers -> 3-class Classifier.
    Trained with joint multi-task loss: L_total = L_classification + lambda * L_reconstruction.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        latent_dim: int = 16,
        kan_hidden_dim: int = 16,
        grid_size: int = 5,
        spline_order: int = 3,
        reconstruction_weight: float = 0.15,
        ablation: str | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.kan_hidden_dim = kan_hidden_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.reconstruction_weight = 0.0 if ablation == "autoencoder" else reconstruction_weight
        self.ablation = ablation

        self.autoencoder = nn.Linear(input_dim, latent_dim) if ablation == "autoencoder" else Autoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.attention = None if ablation == "attention" else LatentFeatureAttention(latent_dim=latent_dim)
        self.kan1 = (nn.Sequential(nn.Linear(latent_dim, kan_hidden_dim), nn.GELU()) if ablation == "kan"
                     else KANLinear(latent_dim, kan_hidden_dim, grid_size=grid_size, spline_order=spline_order))
        self.norm1 = nn.LayerNorm(kan_hidden_dim)
        self.kan2 = (nn.Sequential(nn.Linear(kan_hidden_dim, kan_hidden_dim), nn.GELU()) if ablation == "kan"
                     else KANLinear(kan_hidden_dim, kan_hidden_dim, grid_size=grid_size, spline_order=spline_order))
        self.norm2 = nn.LayerNorm(kan_hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(kan_hidden_dim, kan_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(kan_hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> dict:
        z, x_rec = (self.autoencoder(x), None) if self.ablation == "autoencoder" else self.autoencoder(x)
        z_attn, attn_weights = self.attention(z) if self.attention is not None else (z, None)
        h = self.norm1(self.kan1(z_attn))
        h = self.norm2(self.kan2(h))
        logits = self.classifier(h)
        probs = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probabilities": probs,
            "x_reconstructed": x_rec,
            "latent": z,
            "latent_attended": z_attn,
            "attention_weights": attn_weights,
        }

    def predict_proba(self, x) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            return self.forward(t)["probabilities"].cpu().numpy()

    def predict(self, x) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=-1)

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor, class_weights: torch.Tensor = None) -> dict:
        out = self.forward(x)
        cls_loss = F.cross_entropy(out["logits"], y, weight=class_weights)
        rec_loss = F.mse_loss(out["x_reconstructed"], x) if out["x_reconstructed"] is not None else cls_loss.new_zeros(())
        total_loss = cls_loss + self.reconstruction_weight * rec_loss
        return {
            "total_loss": total_loss,
            "classification_loss": cls_loss,
            "reconstruction_loss": rec_loss,
            "logits": out["logits"],
            "probabilities": out["probabilities"],
        }
