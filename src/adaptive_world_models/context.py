"""Deterministic support-set context, without physical parameter supervision."""

import torch
from torch import nn


class ContextDynamics(nn.Module):
    def __init__(self, normalization, width=64, encoder_width=32, context_dim=2):
        super().__init__()
        for key, value in normalization.items():
            self.register_buffer(key, value.detach().clone())
        self.encoder = nn.Sequential(
            nn.Linear(11, encoder_width),
            nn.Tanh(),
            nn.Linear(encoder_width, encoder_width),
            nn.Tanh(),
        )
        self.context_head = nn.Sequential(nn.Linear(encoder_width, context_dim), nn.Tanh())
        self.network = nn.Sequential(
            nn.Linear(6 + context_dim, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 5),
        )

    def encode(self, support, enabled=True):
        states, actions, targets = support
        features = torch.cat(
            (
                (states - self.state_mean) / self.state_std,
                actions,
                (targets - states - self.delta_mean) / self.delta_std,
            ),
            -1,
        )
        context = self.context_head(self.encoder(features).mean(0))
        return context if enabled else context * 0.0

    def forward(self, states, actions, context):
        features = torch.cat(
            (
                (states - self.state_mean) / self.state_std,
                actions,
                context.expand(*states.shape[:-1], -1),
            ),
            -1,
        )
        return states + self.network(features) * self.delta_std + self.delta_mean


class ConditionedDynamics(nn.Module):
    """Hold a support-only context fixed throughout every query rollout."""

    def __init__(self, model, context):
        super().__init__()
        self.model = model
        self.register_buffer("context", context.detach().clone())
        self.register_buffer("state_std", model.state_std.detach().clone())
        self.register_buffer("delta_std", model.delta_std.detach().clone())

    def forward(self, states, actions):
        return self.model(states, actions, self.context)


def independent_pool(task, pool):
    """Twenty episodes: three disjoint four-episode supports, eight fixed queries."""
    if len(task["states"]) != 20 or pool not in (0, 1, 2):
        raise ValueError("Expected twenty episodes and a support pool in 0..2")
    return {
        "id": task["id"],
        **{
            key: torch.cat((task[key][4 * pool : 4 * (pool + 1)], task[key][12:]))
            for key in ("states", "actions")
        },
    }


def shuffled_deltas(support, permutation):
    """Destroy input/delta pairing while preserving both empirical marginals."""
    states, actions, targets = support
    return states, actions, states + (targets - states)[permutation]
