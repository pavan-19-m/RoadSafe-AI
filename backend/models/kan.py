"""
Kolmogorov-Arnold Network (KAN) Implementation for Tabular Classification.

Based on the Kolmogorov-Arnold representation theorem:
f(x) = sum_q Phi_q( sum_p phi_{q,p}(x_p) )

Unlike traditional MLPs that place fixed non-linear activation functions on nodes
and linear weights on edges, a KAN places learnable 1D univariate spline functions
on edges:
phi(x) = w_base * silu(x) + sum_k c_k * B_k(x)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def b_splines(x: torch.Tensor, grid: torch.Tensor, spline_order: int = 3) -> torch.Tensor:
    """
    Compute B-spline bases using Cox-de Boor recursion.
    Args:
        x: Input tensor of shape (batch_size, in_features)
        grid: Grid knot points of shape (in_features, grid_size + 2 * spline_order + 1)
        spline_order: Polynomial order of the B-splines (default: 3 = cubic)
    Returns:
        bases: Evaluated B-spline bases of shape (batch_size, in_features, grid_size + spline_order)
    """
    x = x.unsqueeze(-1)
    grid = grid.unsqueeze(0)

    # Order 0 basis: step indicator function
    bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).to(x.dtype)

    # Higher order recursion
    for k in range(1, spline_order + 1):
        left_denom = grid[:, :, k:-1] - grid[:, :, :-(k + 1)]
        right_denom = grid[:, :, k + 1:] - grid[:, :, 1:-k]

        left_term = torch.where(
            left_denom > 1e-7,
            (x - grid[:, :, :-(k + 1)]) / left_denom * bases[:, :, :-1],
            torch.zeros_like(bases[:, :, :-1])
        )
        right_term = torch.where(
            right_denom > 1e-7,
            (grid[:, :, k + 1:] - x) / right_denom * bases[:, :, 1:],
            torch.zeros_like(bases[:, :, 1:])
        )
        bases = left_term + right_term

    return bases


class KANLinear(nn.Module):
    """
    KAN Linear Layer with learnable B-spline univariate basis functions.
    Replaces standard Linear layer y = xW + b with learnable non-linear activations.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: tuple = (-1.0, 1.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_base = scale_base
        self.scale_spline = scale_spline

        # Setup knot grid for B-splines
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            grid_size + 2 * spline_order + 1,
            dtype=torch.float32
        )
        self.register_buffer("grid", grid.unsqueeze(0).repeat(in_features, 1))

        # Base linear weight
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        # Learnable spline coefficients
        num_spline_bases = grid_size + spline_order
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, num_spline_bases))
        self.spline_scaler = nn.Parameter(torch.ones(out_features, in_features))

        self.reset_parameters(scale_noise)

    def reset_parameters(self, scale_noise: float):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (torch.rand_like(self.spline_weight) - 0.5) * scale_noise
            self.spline_weight.copy_(noise)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(F.silu(x), self.base_weight)

        x_clamped = torch.clamp(x, self.grid[0, 0].item() + 1e-4, self.grid[0, -1].item() - 1e-4)
        bases = b_splines(x_clamped, self.grid, self.spline_order)

        scaled_spline = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_output = torch.einsum("bik,oik->bo", bases, scaled_spline)

        return base_output + self.scale_spline * spline_output


class StandaloneKAN(nn.Module):
    """
    Model 3: Standalone Kolmogorov-Arnold Network for Multiclass Classification.
    Constructs a multi-layer KAN directly from tabular input features to class logits.
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        hidden_dims: list = None,
        grid_size: int = 5,
        spline_order: int = 3
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [32, 16]

        dims = [input_dim] + hidden_dims + [num_classes]
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for in_d, out_d in zip(dims[:-1], dims[1:]):
            self.layers.append(
                KANLinear(in_d, out_d, grid_size=grid_size, spline_order=spline_order)
            )
            self.norms.append(nn.LayerNorm(out_d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = norm(x)
        return x

    def predict_proba(self, x) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            return probs.cpu().numpy()

    def predict(self, x) -> np.ndarray:
        probs = self.predict_proba(x)
        return np.argmax(probs, axis=-1)
