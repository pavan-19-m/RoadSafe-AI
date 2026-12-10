"""Feature-wise Latent Attention mechanism for HAKA."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentFeatureAttention(nn.Module):
    """
    Computes feature-to-feature attention weights over latent dimensions z in R^(B x D)
    by treating each latent dimension as a token with learned embeddings, plus a
    squeeze-and-excitation feature gate.
    """

    def __init__(self, latent_dim: int, dropout: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_k = 8

        self.q_proj = nn.Linear(1, self.d_k)
        self.k_proj = nn.Linear(1, self.d_k)
        self.v_proj = nn.Linear(1, self.d_k)
        self.out_proj = nn.Linear(self.d_k, 1)
        self.feature_pos_embed = nn.Parameter(torch.randn(1, latent_dim, self.d_k) * 0.02)

        self.gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: (B, D) -> tokens (B, D, 1)
        tokens = z.unsqueeze(-1)
        q = self.q_proj(tokens) + self.feature_pos_embed  # (B, D, d_k)
        k = self.k_proj(tokens) + self.feature_pos_embed
        v = self.v_proj(tokens)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, D, D)
        attn_matrix = F.softmax(scores, dim=-1)
        attended = torch.matmul(attn_matrix, v)  # (B, D, d_k)
        attended_scalar = self.out_proj(attended).squeeze(-1)  # (B, D)

        gate_weights = self.gate(z)  # (B, D)
        combined = attended_scalar + (z * gate_weights)
        output = self.norm(z + self.dropout(combined))
        # Return mean incoming attention weight per latent dimension (B, D)
        latent_importance = attn_matrix.mean(dim=1)
        return output, latent_importance
