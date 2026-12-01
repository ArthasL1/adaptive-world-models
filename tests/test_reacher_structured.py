"""Geometry, source-only normalization and exact meta-gradients for the angular model."""

from collections import OrderedDict

import numpy as np
import torch
from torch.func import functional_call

from adaptive_world_models.adaptation import adapt, prediction_loss
from adaptive_world_models.data import fit_normalization
from adaptive_world_models.reacher_geometry import circle_defect, prediction_views, project_angles
from adaptive_world_models.reacher_structured import (
    AngularDynamicsModel,
    angular_increments,
    structured_normalization,
)


def fixture():
    torch.manual_seed(811)
    states = project_angles(torch.randn(2, 8, 6, dtype=torch.float64))
    actions = torch.randn(2, 7, 2, dtype=torch.float64)
    tasks = [{"states": states, "actions": actions}]
    return AngularDynamicsModel(5, structured_normalization(tasks)).double(), states, actions


def test_increment_wrap_and_source_normalization():
    a = torch.tensor([np.pi - 0.01, -np.pi + 0.01], dtype=torch.float64)
    s = torch.tensor([[a[0].cos(), a[0].sin(), 1, 0, 2, 3]], dtype=torch.float64)
    t = torch.tensor([[a[1].cos(), a[1].sin(), 1, 0, 4, 2]], dtype=torch.float64)
    torch.testing.assert_close(
        angular_increments(s, t), torch.tensor([[0.02, 0, 2, -1]], dtype=torch.float64)
    )
    _, states, actions = fixture()
    tasks = [{"states": states, "actions": actions}]
    norm = structured_normalization(tasks)
    for key, value in fit_normalization(tasks).items():
        assert torch.equal(value, norm[key])


def test_geometry_survives_adaptation_and_labels_do_not_enter_rollout():
    model, states, actions = fixture()
    batch = (states[:, 0], actions[:, 0], states[:, 1])
    weights = adapt(model, batch, 0.01, 2)
    x = states[:, 0]
    for _ in range(100):
        x = functional_call(model, weights, (x, actions[:, 0]))
        assert circle_defect(x).max() < 1e-12
    before = prediction_views(model, weights, states, actions)
    changed = states.clone()
    changed[:, 1:] += 3
    after = prediction_views(model, weights, changed, actions)
    assert np.array_equal(before["raw"]["states"], after["raw"]["states"])


def test_second_order_meta_gradient_matches_finite_difference():
    model, states, actions = fixture()
    support = (states[:, 0], actions[:, 0], states[:, 1])
    query = (states[:, 2], actions[:, 2], states[:, 3])
    initial = OrderedDict(model.named_parameters())
    name = "network.4.bias"

    def objective(parameters, graph=False):
        adapted = adapt(model, support, 0.03, 2, create_graph=graph, parameters=parameters)
        return prediction_loss(model, adapted, query)

    gradient = torch.autograd.grad(objective(initial, True), initial[name])[0]
    step = 1e-5
    for index in range(4):
        offset = torch.zeros_like(initial[name])
        offset[index] = step
        plus, minus = OrderedDict(initial), OrderedDict(initial)
        plus[name] = (initial[name].detach() + offset).requires_grad_()
        minus[name] = (initial[name].detach() - offset).requires_grad_()
        estimate = (objective(plus) - objective(minus)) / (2 * step)
        torch.testing.assert_close(gradient[index], estimate, rtol=2e-4, atol=2e-6)
