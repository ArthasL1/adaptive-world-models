"""Physical validity and leakage checks for the Reacher transfer pilot."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptive_world_models.reacher_pilot import (
    joint_state,
    make_reacher,
    prediction_errors,
    validate_protocol,
)


def test_gains_change_only_the_intended_actuator():
    base = make_reacher({"shoulder_scale": 1.0, "wrist_scale": 1.0}, 123)
    changed = make_reacher({"shoulder_scale": 0.6, "wrist_scale": 1.4}, 123)
    try:
        np.testing.assert_allclose(
            changed.physics.named.model.actuator_gear["shoulder"],
            0.6 * base.physics.named.model.actuator_gear["shoulder"],
        )
        np.testing.assert_allclose(
            changed.physics.named.model.actuator_gear["wrist"],
            1.4 * base.physics.named.model.actuator_gear["wrist"],
        )
        np.testing.assert_array_equal(
            changed.physics.model.dof_damping, base.physics.model.dof_damping
        )
        np.testing.assert_array_equal(changed.physics.model.body_mass, base.physics.model.body_mass)
    finally:
        base.close()
        changed.close()


def test_same_state_and_action_reveal_hidden_gain_and_replay_exactly():
    states = []
    for gain in (1.0, 1.0, 0.6):
        env = make_reacher({"shoulder_scale": gain, "wrist_scale": 1.0}, 125)
        try:
            env.reset()
            initial = joint_state(env.physics)
            env.step(np.array([1.0, 0.0]))
            states.append((initial, joint_state(env.physics)))
        finally:
            env.close()
    np.testing.assert_array_equal(states[0], states[1])
    np.testing.assert_array_equal(states[0][0], states[2][0])
    assert np.max(np.abs(states[0][1] - states[2][1])) > 1e-5
    assert states[0][0].shape == (6,)
    np.testing.assert_allclose((states[0][0][:4].reshape(2, 2) ** 2).sum(-1), 1, atol=2e-7)


def test_goal_location_does_not_change_joint_dynamics():
    envs = [make_reacher({"shoulder_scale": 1.0, "wrist_scale": 1.0}, 126) for _ in range(2)]
    try:
        for env in envs:
            env.reset()
        envs[1].physics.named.model.geom_pos["target", "x"] += 0.1
        envs[1].physics.forward()
        for _ in range(5):
            for env in envs:
                env.step(np.array([0.5, -0.2]))
            np.testing.assert_array_equal(
                joint_state(envs[0].physics), joint_state(envs[1].physics)
            )
    finally:
        for env in envs:
            env.close()


def test_recursive_prediction_does_not_use_intermediate_states():
    class ScalarModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.001))
            self.register_buffer("state_std", torch.ones(1))

        def forward(self, states, actions):
            return self.weight * states + actions

    model = ScalarModel()
    states, actions = torch.ones(8, 101, 1), torch.zeros(8, 100, 1)
    first = prediction_errors(model, {}, states, actions)
    states[:, 1:-1] = 10
    second = prediction_errors(model, {}, states, actions)
    np.testing.assert_array_equal(first[:, -1, 0], second[:, -1, 0])
    assert not np.array_equal(first[:, -1, 1], second[:, -1, 1])


def test_pilot_budget_and_task_partition_are_fixed():
    protocol = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/reacher_pilot.json").read_text()
    )
    validate_protocol(protocol)
    assert len(protocol["validation_collection_seeds"]) == 3
    assert not any("test" in key for key in protocol)
