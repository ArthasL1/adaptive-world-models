"""Differentiable inner-loop SGD for exact, second-order MAML."""

from collections import OrderedDict

import torch
from torch.func import functional_call


def prediction_loss(model, parameters, batch):
    states, actions, targets = batch
    predictions = functional_call(model, parameters, (states, actions))
    return ((predictions - targets) / model.delta_std).square().mean()


def sequence_loss(model, parameters, batch, mode: str):
    """Mean delta-normalized error over valid targets, with full rollout gradients.

    Teacher forcing uses the identical targets and weights as open-loop training.
    Inner-loop adaptation remains the original one-step objective in all cases.
    """
    states, actions, valid = batch
    if mode == "teacher_forced":
        return prediction_loss(
            model, parameters, (states[:, :-1][valid], actions[valid], states[:, 1:][valid])
        )
    if mode != "open_loop":
        raise ValueError(f"Unknown sequence loss: {mode}")
    if actions.shape[1] == 1:
        return prediction_loss(model, parameters, (states[:, 0], actions[:, 0], states[:, 1]))
    prediction = states[:, 0]
    active = torch.arange(len(states), device=states.device)
    total = states.new_zeros(())
    for step in range(actions.shape[1]):
        keep = valid[active, step]
        active, prediction = active[keep], prediction[keep]
        if not len(active):
            break
        prediction = functional_call(model, parameters, (prediction, actions[active, step]))
        total = total + ((prediction - states[active, step + 1]) / model.delta_std).square().sum()
    return total / (valid.sum() * states.shape[-1])


def adapt(
    model, batch, learning_rate: float, steps: int, create_graph: bool = False, parameters=None
):
    """Adapt named weights, optionally starting from supplied differentiable fast weights."""
    if parameters is None:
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
