"""Geometry intervention preserves labels, action conditioning, and historical dynamics."""

from collections import OrderedDict

import numpy as np
import torch

from adaptive_world_models.models import DynamicsModel
from adaptive_world_models.reacher_geometry import prediction_views, project_angles
from adaptive_world_models.reacher_pilot import prediction_errors


def fixture():
    torch.manual_seed(902)
    norm = {
        "state_mean": torch.zeros(6),
        "state_std": torch.ones(6),
        "delta_mean": torch.zeros(6),
        "delta_std": torch.full((6,), 0.1),
    }
    model = DynamicsModel(6, 2, 8, norm)
    states = torch.randn(2, 8, 6)
    states[..., :4] = project_angles(states)[..., :4]
    actions = torch.randn(2, 7, 2)
    return model, states, actions


def test_projection_preserves_velocities_and_defines_zero_pair():
    x = torch.tensor([[3.0, 4.0, 0.0, 0.0, 2.0, -3.0]], dtype=torch.float64)
    y = project_angles(x)
    assert torch.equal(x[:, 4:], y[:, 4:])
    torch.testing.assert_close(y[:, :4], torch.tensor([[0.6, 0.8, 1.0, 0.0]], dtype=torch.float64))
    torch.testing.assert_close(
        y[:, :4].reshape(-1, 2, 2).square().sum(-1), torch.ones(1, 2, dtype=torch.float64)
    )
    torch.testing.assert_close(project_angles(y), y)


def test_raw_replay_is_exact_and_projection_does_not_change_first_step_feedback():
    model, states, actions = fixture()
    weights = OrderedDict(model.named_parameters())
    old = prediction_errors(model, weights, states, actions)
    new = prediction_views(model, weights, states, actions)
    assert np.array_equal(old[..., 0], new["raw"]["nmse"])
    assert np.array_equal(old[..., 1], new["raw"]["teacher"])
    assert np.array_equal(
        new["output_projection"]["states"][:, 0], new["recursive_projection"]["states"][:, 0]
    )
    assert np.array_equal(
        new["raw"]["states"][..., 4:], new["output_projection"]["states"][..., 4:]
    )


def test_future_query_labels_cannot_change_recursive_predictions():
    model, states, actions = fixture()
    weights = OrderedDict(model.named_parameters())
    before = prediction_views(model, weights, states, actions)
    changed = states.clone()
    changed[:, 1:] += 1.234
    after = prediction_views(model, weights, changed, actions)
    for mode in before:
        assert np.array_equal(before[mode]["states"], after[mode]["states"])
        assert not np.array_equal(before[mode]["nmse"], after[mode]["nmse"])
