"""Checks for errors that would invalidate adaptation comparisons."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from adaptive_world_models.adaptation import adapt, prediction_loss
from adaptive_world_models.config import load_config, validate_config
from adaptive_world_models.data import fit_normalization, transitions
from adaptive_world_models.environments import make_environment, observation_vector
from adaptive_world_models.evaluation import rollout_errors, support_batch


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("delta_std", torch.ones(1, dtype=torch.float64))

    def forward(self, states, actions):
        return states * self.weight


def test_exact_maml_gradient_includes_inner_hessian():
    model = ScalarModel()
    tensor = lambda value: torch.tensor([[value]], dtype=torch.float64)
    support = (tensor(1), tensor(0), tensor(2))
    query = (tensor(2), tensor(0), tensor(1))
    adapted = adapt(model, support, learning_rate=0.1, steps=1, create_graph=True)
    (gradient,) = torch.autograd.grad(prediction_loss(model, adapted, query), model.weight)
    # w' = 0.8*w + 0.4; d[(2*w' - 1)^2]/dw at w=1 is 4.48.
    assert gradient.item() == pytest.approx(4.48)
    assert model.weight.item() == 1.0


def test_test_time_adaptation_does_not_mutate_initialization():
    model = ScalarModel()
    batch = tuple(torch.tensor([[value]], dtype=torch.float64) for value in (1, 0, 2))
    adapted = adapt(model, batch, learning_rate=0.1, steps=3)
    assert model.weight.item() == 1.0
    assert adapted["weight"].item() > 1.0


def test_config_rejects_parameter_overlap_between_splits():
    config = load_config(Path(__file__).parents[1] / "configs/cartpole_pilot.json")
    config["environments"]["test_id"][0] = {
        **config["environments"]["train"][0],
        "id": "different_name_same_environment",
    }
    with pytest.raises(ValueError, match="disjoint"):
        validate_config(config)


def test_support_is_nested_and_query_episodes_are_disjoint():
    task = {"states": torch.arange(33.0).reshape(3, 11, 1), "actions": torch.zeros(3, 10, 1)}
    small = support_batch(task, 1, 3, 42)
    large = support_batch(task, 1, 8, 42)
    assert torch.equal(small[0], large[0][:3])
    query = transitions(task, 1, 3)
    assert max(large[2]).item() < min(query[0]).item()


def test_normalization_fits_training_data_only():
    training = {"states": torch.tensor([[[0.0], [2.0], [4.0]]]), "actions": torch.zeros(1, 2, 1)}
    statistics = fit_normalization([training])
    assert statistics["state_mean"].item() == pytest.approx(1.0)
    assert statistics["delta_mean"].item() == pytest.approx(2.0)
    assert statistics["delta_std"].item() > 0


class ActionIntegrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state_std", torch.ones(1))

    def forward(self, states, actions):
        return states + actions


def test_rollout_never_uses_true_intermediate_states():
    task = {
        "states": torch.arange(6.0).reshape(1, 6, 1).repeat(2, 1, 1),
        "actions": torch.ones(2, 5, 1),
    }
    task["states"][1, 1:5] = 999
    errors = rollout_errors(ActionIntegrator(), {}, task, 1, [5], stride=20)
    assert errors[5] == 0


@pytest.mark.parametrize("field,value", [("actuator_scale", 1.4), ("damping_addition", 0.2)])
def test_physical_interventions_change_matched_trajectories(field, value):
    nominal = {"actuator_scale": 1.0, "damping_addition": 0.05}
    changed = copy.deepcopy(nominal)
    changed[field] = value
    trajectories = []
    for specification in (nominal, changed):
        env = make_environment("cartpole", "swingup", specification, 10)
        try:
            env.reset()
            for _ in range(30):
                time_step = env.step(np.array([0.8]))
            trajectories.append(observation_vector(time_step))
        finally:
            env.close()
    assert np.linalg.norm(trajectories[0] - trajectories[1]) > 1e-3
