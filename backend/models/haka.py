"""
Hybrid Attention–KAN–Autoencoder (HAKA) Model Architecture.

Components:
1. Autoencoder:
   - Encoder: Projects tabular accident inputs to compact latent code z
   - Decoder: Reconstructs original inputs for unsupervised regularization
2. Latent Feature Attention:
   - Feature gating and self-attention over latent dimensions
3. Kolmogorov-Arnold Network (KAN):
   - Multi-layer KAN with learnable B-spline univariate basis functions
4. Multi-Class Severity Head:
   - Outputs calibrated probabilities for Minor (0), Serious (1), Fatal (2)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .autoencoder import Autoencoder
from .attention import LatentFeatureAttention
from .kan import KANLinear


class HAKAModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        latent_dim: int = 16,
        kan_hidden_dim: int = 16,
        grid_size: int = 5,
        spline_order: int = 3,
        reconstruction_weight: float = 0.15,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.reconstruction_weight = reconstruction_weight

        # 1. Autoencoder (Representation Learning & Reconstruction)
        self.autoencoder = Autoencoder(input_dim=input_dim, latent_dim=latent_dim)

        # 2. Latent Attention Mechanism
        self.attention = LatentFeatureAttention(latent_dim=latent_dim)

        # 3. Kolmogorov-Arnold Network (KAN) Layers
        self.kan1 = KANLinear(latent_dim, kan_hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.norm1 = nn.LayerNorm(kan_hidden_dim)
        self.kan2 = KANLinear(kan_hidden_dim, kan_hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.norm2 = nn.LayerNorm(kan_hidden_dim)

        # 4. Final Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(kan_hidden_dim, kan_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(kan_hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor):
        # Autoencoder encoding and reconstruction
        z = self.autoencoder.encode(x)
        x_rec = self.autoencoder.decode(z)

        # Attention weighting
        z_attn, attn_weights = self.attention(z)

        # KAN spline-based transformations
        h = self.norm1(self.kan1(z_attn))
        h = self.norm2(self.kan2(h))

        # Classification logits and probabilities
        logits = self.classifier(h)
        probabilities = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probabilities": probabilities,
            "x_reconstructed": x_rec,
            "latent": z,
            "latent_attended": z_attn,
            "attention_weights": attn_weights,
        }

    def predict_proba(self, x) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            outputs = self.forward(x)
            return outputs["probabilities"].cpu().numpy()

    def predict(self, x) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.argmax(probs, axis=-1)

    def compute_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        class_weights: torch.Tensor = None
    ) -> dict:
        outputs = self.forward(x)
        logits = outputs["logits"]
        x_rec = outputs["x_reconstructed"]

        cls_loss = F.cross_entropy(logits, y, weight=class_weights)
        rec_loss = F.mse_loss(x_rec, x)
        total_loss = cls_loss + (self.reconstruction_weight * rec_loss)

        return {
            "total_loss": total_loss,
            "classification_loss": cls_loss,
            "reconstruction_loss": rec_loss,
            "logits": logits,
            "probabilities": outputs["probabilities"]
        }
