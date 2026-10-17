"""Differentiable inner-loop SGD for exact, second-order MAML."""

from collections import OrderedDict

import torch
from torch.func import functional_call


def prediction_loss(model, parameters, batch):
    states, actions, targets = batch
    predictions = functional_call(model, parameters, (states, actions))
    return ((predictions - targets) / model.delta_std).square().mean()


def adapt(model, batch, learning_rate: float, steps: int, create_graph: bool = False):
    parameters = OrderedDict(model.named_parameters())
    for _ in range(steps):
        loss = prediction_loss(model, parameters, batch)
        gradients = torch.autograd.grad(loss, tuple(parameters.values()), create_graph=create_graph)
        parameters = OrderedDict(
            (name, parameter - learning_rate * gradient)
            for (name, parameter), gradient in zip(parameters.items(), gradients, strict=True)
        )
        if not create_graph:
            parameters = OrderedDict(
                (name, value.detach().requires_grad_(True)) for name, value in parameters.items()
            )
    return parameters
