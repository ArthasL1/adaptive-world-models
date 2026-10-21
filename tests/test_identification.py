"""Scientific checks for support identification and the physical reference model."""

from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch.func import functional_call

from adaptive_world_models.environments import make_environment, observation_vector, reset_episode
from adaptive_world_models.identification import PhysicsPredictor, identify, pool_task, ridge_head
from adaptive_world_models.identification_run import select_ridge
from adaptive_world_models.models import DynamicsModel


def test_physics_reference_matches_independent_transition_and_open_loop():
    theta = [1.3, 0.16]
    env = make_environment(
        "cartpole", "swingup", {"actuator_scale": theta[0], "damping_addition": theta[1]}, 123
    )
    reference = PhysicsPredictor()
    try:
        t = reset_episode(env, {"reset_mode": "stratified"}, 1, 123)
        states, actions = [observation_vector(t)], []
        rng = np.random.default_rng(567)
        for _ in range(100):
            action = rng.uniform(-1, 1, 1)
            actions.append(action)
            states.append(observation_vector(env.step(action)))
        states, actions = np.asarray(states), np.asarray(actions)
        predicted = reference.predict(states[:-1], actions, theta)
        assert np.max(np.abs(predicted - states[1:])) < 5e-5
        rollout = reference.rollout(states[None], actions[None], theta, [10, 100])
        assert np.max(np.abs(rollout[100])) < 1e-3
    finally:
        env.close()
        reference.close()


def test_identification_recovers_hidden_parameters_from_shared_probes():
    reference = PhysicsPredictor()
    rng = np.random.default_rng(321)
    angles = rng.uniform(-np.pi, np.pi, 20)
    states = np.column_stack(
        [rng.uniform(-0.5, 0.5, 20), np.cos(angles), np.sin(angles), rng.normal(size=(20, 2))]
    )
    actions = rng.uniform(-1, 1, (20, 1))
    try:
        targets = reference.predict(states, actions, [1.55, 0.25])
        estimated, diagnostic = identify(reference, (states, actions, targets), np.ones(5))
        assert estimated == pytest.approx([1.55, 0.25], abs=1e-4)
        assert diagnostic["optimizer_success"]
        assert diagnostic["scaled_jacobian_min_singular"] > 0
    finally:
        reference.close()


def test_ridge_head_solves_regularized_support_problem_without_mutation():
    torch.manual_seed(3)
    norm = {
        "state_mean": torch.zeros(5),
        "state_std": torch.ones(5),
        "delta_mean": torch.zeros(5),
        "delta_std": torch.ones(5),
    }
    model = DynamicsModel(5, 1, 8, norm)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    states, actions = torch.randn(20, 5), torch.randn(20, 1)
    targets = model(states, actions).detach() + 0.2
    penalty = 0.01
    params = ridge_head(model, (states, actions, targets), penalty)
    output = functional_call(model, params, (states, actions))
    assert (output - targets).square().mean() < 0.001
    for key, value in before.items():
        assert torch.equal(value, model.state_dict()[key])
    x = model.network[:-1](torch.cat((states, actions), -1)).detach().double()
    x = torch.cat((x, torch.ones_like(x[:, :1])), -1)
    correction = torch.cat(
        (
            (params["network.4.weight"] - before["network.4.weight"]).T,
            (params["network.4.bias"] - before["network.4.bias"])[None],
        )
    ).double()
    normal_residual = x.T @ (x @ correction - 0.2) / len(x) + penalty * correction
    assert normal_residual.abs().max() < 1e-7
    assert torch.equal(
        params["network.0.weight"], OrderedDict(model.named_parameters())["network.0.weight"]
    )


def test_independent_pool_partition_keeps_query_fixed():
    fresh = {
        "states": torch.arange(12.0).reshape(12, 1, 1),
        "actions": torch.arange(12.0).reshape(12, 1, 1),
    }
    old = {
        "id": "task",
        "states": torch.arange(100.0, 112.0).reshape(12, 1, 1),
        "actions": torch.arange(100.0, 112.0).reshape(12, 1, 1),
    }
    pools = [pool_task(fresh, old, i) for i in range(3)]
    assert len(set(torch.cat([x["states"][:4] for x in pools]).ravel().tolist())) == 12
    for p in pools:
        assert torch.equal(p["states"][4:], old["states"][4:])


def test_ridge_selection_weights_types_and_rejects_development_scores():
    rows = []
    for penalty, single, combination in ((0.01, 0.0, 3.0), (0.1, 2.0, 0.0)):
        for split, values in (
            ("validation_single", [single] * 6),
            ("validation_composition", [combination] * 2),
        ):
            rows.extend(
                {"seed": 0, "budget": 20, "penalty": penalty, "split": split, "h10_nmse": v}
                for v in values
            )
    assert select_ridge(rows)["0/20"]["penalty"] == 0.1
    rows[0]["split"] = "test_single"
    with pytest.raises(ValueError, match="validation only"):
        select_ridge(rows)


def test_stationary_unexcited_support_has_no_parameter_information():
    reference = PhysicsPredictor()
    states = np.tile([0.0, 1.0, 0.0, 0.0, 0.0], (5, 1))
    actions = np.zeros((5, 1))
    try:
        targets = reference.predict(states, actions, [1.55, 0.25])
        _, diagnostic = identify(reference, (states, actions, targets), np.ones(5))
        assert diagnostic["scaled_jacobian_min_singular"] < 1e-10
    finally:
        reference.close()
