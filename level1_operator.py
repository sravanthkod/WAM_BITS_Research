"""A low-rank, stable affine Level 1 operator for fixed-rate clips."""

import torch
from torch import nn
from torch.nn import functional as F

from train_level0 import CONTEXT, FRAMES


class Level1(nn.Module):
    """Roll out z_next = exp(A) z + b, starting from the last observed state."""

    def __init__(self, width, rank):
        super().__init__()
        if not 0 < rank <= width:
            raise ValueError("rank must be between 1 and the latent width")
        self.basis = nn.Parameter(torch.randn(width, rank) / width**0.5)
        self.register_buffer("upper", torch.triu_indices(rank, rank, 1), persistent=False)
        self.rotation = nn.Parameter(torch.zeros(self.upper.shape[1]))
        self.log_decay = nn.Parameter(torch.full((rank,), -3.0))
        self.drift = nn.Parameter(torch.zeros(rank))

    def affine(self):
        basis, _ = torch.linalg.qr(self.basis, mode="reduced")
        rank = self.drift.numel()
        upper = self.basis.new_zeros(rank, rank)
        upper[self.upper[0], self.upper[1]] = self.rotation
        generator = upper - upper.T - F.softplus(self.log_decay).diag()
        eye = torch.eye(rank, device=basis.device, dtype=basis.dtype)
        # The generator acts only in this subspace, so its complement has identity dynamics.
        transition = torch.eye(len(basis), device=basis.device, dtype=basis.dtype)
        transition = transition + basis @ (torch.matrix_exp(generator) - eye) @ basis.T
        return transition, basis @ self.drift

    def forward(self, context):
        transition, bias = self.affine()
        state = context[:, -1]
        forecast = []
        for _ in range(FRAMES - CONTEXT):
            state = state @ transition.T + bias
            forecast.append(state)
        return torch.stack(forecast, dim=1)


class VelocityLevel1(Level1):
    """A lifted affine recurrence on position and velocity."""

    def __init__(self, width, rank):
        super().__init__(width, rank)
        self.global_log_decay = nn.Parameter(torch.zeros(()))
        self.register_buffer("slope_numerators", torch.tensor([-3, -1, 1, 3]), persistent=False)

    def affine(self):
        transition, bias = super().affine()
        return transition * torch.sigmoid(-self.global_log_decay), bias

    def forward(self, context, observed_velocity=True):
        if observed_velocity and context.shape[1] < len(self.slope_numerators):
            raise ValueError("velocity initialization requires four observed states")
        transition, bias = self.affine()
        position = context[:, -1]
        # Least-squares slope on the last four equally spaced observed states.
        slope = self.slope_numerators.to(dtype=context.dtype)
        velocity = (slope @ context[:, -4:]) / 10 if observed_velocity else torch.zeros_like(position)
        forecast = []
        for _ in range(FRAMES - CONTEXT):
            velocity = velocity @ transition.T + bias
            position = position + velocity
            forecast.append(position)
        return torch.stack(forecast, dim=1)
