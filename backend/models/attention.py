"""
Latent Feature Attention Mechanism for Tabular Accident Representations.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentFeatureAttention(nn.Module):
    def __init__(self, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim

        self.gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Sigmoid()
        )

        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(latent_dim, latent_dim)
        self.v_proj = nn.Linear(latent_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)

        self.norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor):
        gate_weights = self.gate(z)

        q = self.q_proj(z)
        k = self.k_proj(z)
        v = self.v_proj(z)

        scale = 1.0 / math.sqrt(self.latent_dim)
        scores = torch.sum(q * k, dim=-1, keepdim=True) * scale
        attn_weight = torch.sigmoid(scores)

        attended = v * attn_weight + (z * gate_weights)
        output = self.norm(z + self.dropout(self.out_proj(attended)))

        return output, gate_weights
