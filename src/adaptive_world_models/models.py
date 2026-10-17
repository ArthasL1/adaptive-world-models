"""Compact residual dynamics model shared by every learned baseline."""

import torch
from torch import nn


class DynamicsModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, width: int, normalization: dict):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, state_dim),
        )
        for name, value in normalization.items():
            self.register_buffer(name, value.detach().clone())

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat(((states - self.state_mean) / self.state_std, actions), dim=-1)
        return states + self.network(inputs) * self.delta_std + self.delta_mean
