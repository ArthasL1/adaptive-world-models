"""Analytical and leakage checks for frozen-model error decomposition."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptive_world_models.replication import collection_config, prediction_trace, streams
from adaptive_world_models.stability import episode_errors


class ScalarDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.2, dtype=torch.float64))
        self.register_buffer("state_std", torch.tensor([2.0], dtype=torch.float64))
        self.register_buffer("delta_std", torch.tensor([0.5], dtype=torch.float64))

    def forward(self, states, actions):
        return self.weight * states + actions


def example():
    return (
        ScalarDynamics(),
        torch.ones(8, 101, 1, dtype=torch.float64),
        torch.zeros(8, 100, 1, dtype=torch.float64),
    )


def test_exact_teacher_and_recursive_error_decomposition():
    model, states, actions = example()
    trace = prediction_trace(model, OrderedDict(model.named_parameters()), states, actions)
    values = trace["terms"]
    expected = ((1.2 ** np.arange(1, 101) - 1) / 2) ** 2
    np.testing.assert_allclose(values[0, :, 0], expected, rtol=1e-12)
    np.testing.assert_allclose(values[..., 1], 0.01, rtol=1e-12)
    np.testing.assert_allclose(values[..., 0], values[..., 1:4].sum(-1), rtol=1e-12)
    assert trace["identity_relative_gap"] < 1e-12
    assert np.all(values[:, 0, 2:4] == 0)


def test_recursive_branch_never_uses_intermediate_truth():
    model, states, actions = example()
    base = prediction_trace(model, {}, states, actions)["terms"]
    changed = states.clone()
    changed[:, 1:-1] = 99
    other = prediction_trace(model, {}, changed, actions)["terms"]
    assert np.array_equal(base[:, -1, 0], other[:, -1, 0])
    assert not np.array_equal(base[:, -1, 1], other[:, -1, 1])


def test_horizon_metrics_match_existing_episode_evaluator():
    model, states, actions = example()
    task = {"states": states, "actions": actions}
    expected = episode_errors(model, {}, task, 0, [1, 10, 100])
    trace = prediction_trace(model, {}, states, actions)
    for horizon, errors in expected.items():
        np.testing.assert_array_equal(trace["terms"][:, horizon - 1, 0], errors)


def test_negative_cross_term_is_retained():
    model, states, actions = example()
    states[:, 1:] = 1.3
    values = prediction_trace(model, {}, states, actions)["terms"]
    assert values[0, 1, 3] < 0
    np.testing.assert_allclose(values[..., 0], values[..., 1:4].sum(-1), rtol=1e-12, atol=1e-14)


def test_three_collections_have_disjoint_streams_and_fixed_physics():
    path = Path(__file__).resolve().parents[1] / "configs/cartpole_replication.json"
    protocol = json.loads(path.read_text())
    configs = [collection_config(protocol, i) for i in range(3)]
    seen = set()
    for config in configs:
        current = streams(config)
        assert len(current) == 28 * 12
        assert not current & seen
        seen |= current
        assert config["environments"] == configs[0]["environments"]
        assert config["data"]["support_episodes"] == 4
        assert config["data"]["steps"] == 100
    assert not streams(collection_config(protocol, 0, smoke=True)) & seen
