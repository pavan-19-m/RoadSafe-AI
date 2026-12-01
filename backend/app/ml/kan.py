"""Genuine Kolmogorov-Arnold Network (KAN) using Cox-de Boor B-spline univariate basis functions."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def b_splines(x: torch.Tensor, grid: torch.Tensor, spline_order: int = 3) -> torch.Tensor:
    x = x.unsqueeze(-1)
    grid = grid.unsqueeze(0)
    bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).to(x.dtype)

    for k in range(1, spline_order + 1):
        left_denom = grid[:, :, k:-1] - grid[:, :, :-(k + 1)]
        right_denom = grid[:, :, k + 1:] - grid[:, :, 1:-k]

        left_term = torch.where(
            left_denom > 1e-7,
            (x - grid[:, :, :-(k + 1)]) / left_denom * bases[:, :, :-1],
            torch.zeros_like(bases[:, :, :-1]),
        )
        right_term = torch.where(
            right_denom > 1e-7,
            (grid[:, :, k + 1:] - x) / right_denom * bases[:, :, 1:],
            torch.zeros_like(bases[:, :, 1:]),
        )
        bases = left_term + right_term
    return bases


class KANLinear(nn.Module):
    """Learnable univariate B-spline + SiLU base activation layer on edges."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        grid_range: tuple = (-2.0, 2.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_base = scale_base
        self.scale_spline = scale_spline

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            grid_size + 2 * spline_order + 1,
            dtype=torch.float32,
        )
        self.register_buffer("grid", grid.unsqueeze(0).repeat(in_features, 1))

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        num_bases = grid_size + spline_order
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, num_bases))
        self.spline_scaler = nn.Parameter(torch.ones(out_features, in_features))
        self.reset_parameters(scale_noise)

    def reset_parameters(self, scale_noise: float) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            self.spline_weight.copy_((torch.rand_like(self.spline_weight) - 0.5) * scale_noise)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(F.silu(x), self.base_weight)
        x_clamped = torch.clamp(x, self.grid[0, 0].item() + 1e-4, self.grid[0, -1].item() - 1e-4)
        bases = b_splines(x_clamped, self.grid, self.spline_order)
        scaled_spline = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_output = torch.einsum("bik,oik->bo", bases, scaled_spline)
        return base_output + self.scale_spline * spline_output


class StandaloneKAN(nn.Module):
    """Model 3: Standalone KAN for 3-class accident severity classification."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        hidden_dim: int = 32,
        grid_size: int = 5,
        spline_order: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.grid_size = grid_size
        self.spline_order = spline_order

        self.kan1 = KANLinear(input_dim, hidden_dim, grid_size=grid_size, spline_order=spline_order)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.kan2 = KANLinear(hidden_dim, num_classes, grid_size=grid_size, spline_order=spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.kan1(x))
        return self.kan2(h)

    def predict_proba(self, x) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            logits = self.forward(t)
            return F.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, x) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=-1)
