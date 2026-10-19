"""Ensure retrospective diagnostics reproduce the original deployment path."""

from collections import OrderedDict

import pytest
import torch

from adaptive_world_models.adaptation import adapt
from adaptive_world_models.budget_diagnostic import differentiable_query_loss, vector_gradient
from adaptive_world_models.evaluation import rollout_errors
from adaptive_world_models.models import DynamicsModel


def model_and_task():
    torch.manual_seed(11)
    model = DynamicsModel(
        5,
        1,
        7,
        {
            "state_mean": torch.zeros(5),
            "state_std": torch.ones(5),
            "delta_mean": torch.zeros(5),
            "delta_std": torch.ones(5),
        },
    )
    task = {"states": torch.randn(3, 41, 5), "actions": torch.randn(3, 40, 1)}
    return model, task


def test_differentiable_query_gradient_matches_original_rollout_metric():
    model, task = model_and_task()
    parameters = OrderedDict(model.named_parameters())
    expected = rollout_errors(model, parameters, task, 1, [10], 20, window_horizon=20)[10]
    loss = differentiable_query_loss(model, parameters, task, 1)
    assert float(loss.detach()) == pytest.approx(expected)
    assert torch.isfinite(vector_gradient(loss, parameters)).all()


def test_incremental_diagnostic_updates_equal_original_twenty_step_adaptation():
    model, task = model_and_task()
    support = (task["states"][0, :20], task["actions"][0, :20], task["states"][0, 1:21])
    expected = adapt(model, support, 0.01, 20)
    actual = OrderedDict(model.named_parameters())
    for _ in range(20):
        actual = adapt(model, support, 0.01, 1, parameters=actual)
    assert all(torch.equal(actual[key], value) for key, value in expected.items())
