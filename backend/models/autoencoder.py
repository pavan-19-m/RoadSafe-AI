"""
Tabular Autoencoder Module for Feature Compression and Representation Learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1))
            layers.append(nn.Dropout(p=0.1))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.latent_proj = nn.Linear(prev_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        z = self.latent_proj(h)
        return z


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 16, output_dim: int = 24, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [32, 64]

        layers = []
        prev_dim = latent_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1))
            layers.append(nn.Dropout(p=0.1))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.reconstruct_proj = nn.Linear(prev_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.backbone(z)
        x_rec = self.reconstruct_proj(h)
        return x_rec


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims: list = None):
        super().__init__()
        enc_hidden = hidden_dims if hidden_dims else [64, 32]
        dec_hidden = list(reversed(enc_hidden))

        self.encoder = Encoder(input_dim=input_dim, latent_dim=latent_dim, hidden_dims=enc_hidden)
        self.decoder = Decoder(latent_dim=latent_dim, output_dim=input_dim, hidden_dims=dec_hidden)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return z, x_rec

    def reconstruction_loss(self, x: torch.Tensor, x_rec: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(x_rec, x)
