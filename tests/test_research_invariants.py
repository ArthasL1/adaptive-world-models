"""Checks for errors that would invalidate adaptation comparisons."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from adaptive_world_models.adaptation import adapt, prediction_loss, sequence_loss
from adaptive_world_models.config import dataset_hash, load_config, validate_config
from adaptive_world_models.data import fit_normalization, sample_batch, sequence_pool, transitions
from adaptive_world_models.environments import make_environment, observation_vector, reset_episode
from adaptive_world_models.evaluation import evaluate, rollout_errors, support_batch
from adaptive_world_models.stability import describe_errors, episode_errors


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("delta_std", torch.ones(1, dtype=torch.float64))

    def forward(self, states, actions):
        return states * self.weight


@pytest.mark.parametrize("steps", [1, 3, 20])
def test_exact_maml_gradient_includes_inner_hessian(steps):
    model = ScalarModel()
    tensor = lambda value: torch.tensor([[value]], dtype=torch.float64)
    support = (tensor(1), tensor(0), tensor(2))
    query = (tensor(2), tensor(0), tensor(1))
    adapted = adapt(model, support, learning_rate=0.1, steps=steps, create_graph=True)
    (gradient,) = torch.autograd.grad(prediction_loss(model, adapted, query), model.weight)
    # After k updates: w' = 2 + (w - 2) * 0.8**k.
    expected = 4 * (2 * (2 - 0.8**steps) - 1) * 0.8**steps
    assert gradient.item() == pytest.approx(expected)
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


def test_data_identity_excludes_training_but_includes_collection_order():
    config = load_config(Path(__file__).parents[1] / "configs/cartpole_pilot.json")
    original = dataset_hash(config)
    config["training"]["seeds"] = [0, 1, 2]
    config["evaluation"]["learning_rates"] = [0.1]
    assert dataset_hash(config) == original
    config["environments"] = dict(reversed(list(config["environments"].items())))
    assert dataset_hash(config) != original


def test_stratified_resets_cover_each_partition_and_preserve_physics():
    config = {"reset_mode": "stratified", "support_episodes": 4}
    env = make_environment(
        "cartpole", "swingup", {"actuator_scale": 0.6, "damping_addition": 0.2}, 7
    )
    gear, damping = env.physics.model.actuator_gear.copy(), env.physics.model.dof_damping.copy()
    states = []
    try:
        for episode in range(12):
            states.append(observation_vector(reset_episode(env, config, episode, 100 + episode)))
            np.testing.assert_array_equal(env.physics.model.actuator_gear, gear)
            np.testing.assert_array_equal(env.physics.model.dof_damping, damping)
        for partition in (states[:4], states[4:8], states[8:]):
            assert partition[0][1] > 0.96
            assert partition[1][2] > 0.96
            assert partition[2][1] < -0.96
            assert partition[3][2] < -0.96
    finally:
        env.close()


def test_frozen_maml_uses_meta_initialization_and_never_adapts(monkeypatch):
    from adaptive_world_models import evaluation

    class ScaledIntegrator(ActionIntegrator):
        def __init__(self, amount):
            super().__init__()
            self.amount = nn.Parameter(torch.tensor(float(amount)))

        def forward(self, states, actions):
            return states + actions * self.amount

    selected = {"selected": {"learning_rate": 0.1, "steps": 1}}
    monkeypatch.setattr(evaluation, "select_adaptation", lambda *args: selected)
    monkeypatch.setattr(evaluation, "adapt", lambda model, *args: {"amount": model.amount + 10})
    models = {
        "pretrained": ScaledIntegrator(1),
        "maml": ScaledIntegrator(2),
        "random_init": ScaledIntegrator(0),
    }
    task = {
        "id": "synthetic",
        "states": torch.arange(4.0).reshape(1, 4, 1).repeat(2, 1, 1),
        "actions": torch.ones(2, 3, 1),
    }
    dataset = {key: [task] for key in ("validation", "test_id", "test_composition", "test_ood")}
    config = {
        "data": {"support_episodes": 1},
        "evaluation": {"budgets": [1, 2], "horizons": [1], "rollout_stride": 1},
    }
    rows, _ = evaluate(models, dataset, config, seed=0)
    frozen = [row for row in rows if row["method"] == "maml_frozen"]
    assert all(
        row["nmse"] == 1 and row["adaptation_steps"] == 0 and row["learning_rate"] == 0
        for row in frozen
    )
    assert all(row["nmse"] == 0 for row in rows if row["method"] == "frozen")
    assert models["maml"].amount.item() == 2


def test_nested_source_sampling_preserves_query_and_next_task_randomness():
    pool = (torch.arange(400).reshape(-1, 1),) * 3
    rng_small, rng_large = np.random.default_rng(42), np.random.default_rng(42)
    small = sample_batch(pool, 32, rng_small, nested=True)
    large = sample_batch(pool, 100, rng_large, nested=True)
    assert torch.equal(small[0], large[0][:32])
    assert torch.equal(sample_batch(pool, 64, rng_small)[0], sample_batch(pool, 64, rng_large)[0])
    assert rng_small.integers(9) == rng_large.integers(9)


def test_checkpoint_horizons_use_same_windows_and_explicit_adaptation(monkeypatch):
    from adaptive_world_models import evaluation

    calls = []

    def fake_adapt(model, batch, lr, steps):
        calls.append((lr, steps, len(batch[0])))
        return {}

    monkeypatch.setattr(evaluation, "adapt", fake_adapt)
    task = {
        "states": torch.tensor([0.0, 1.0, 2.0, 30.0, 4.0, 50.0, 6.0])
        .reshape(1, 7, 1)
        .repeat(2, 1, 1),
        "actions": torch.ones(2, 6, 1),
    }
    config = {
        "data": {"support_episodes": 1},
        "evaluation": {"validation_budget": 2, "rollout_stride": 2},
        "checkpoint_selection": {
            "horizon": 1,
            "window_horizon": 3,
            "learning_rate": 0.1,
            "steps": 20,
        },
    }
    assert evaluation.checkpoint_score(ActionIntegrator(), [task], config) == pytest.approx(729 / 2)
    config["checkpoint_selection"]["horizon"] = 3
    assert evaluation.checkpoint_score(ActionIntegrator(), [task], config) == pytest.approx(
        (729 + 2025) / 2
    )
    assert calls == [(0.1, 20, 2), (0.1, 20, 2)]


def test_stability_rollouts_do_not_teacher_force_and_preserve_bad_episodes():
    task = {
        "states": torch.arange(101.0).reshape(1, 101, 1).repeat(3, 1, 1),
        "actions": torch.ones(3, 100, 1),
    }
    task["states"][1:, 1:100] = 999
    errors = episode_errors(ActionIntegrator(), {}, task, 1, [100])
    assert errors[100] == [0.0, 0.0]
    report = describe_errors([0.0, 2.0, float("inf")], threshold=1.0)
    assert report["nonfinite_episodes"] == 1
    assert report["episodes_above_threshold"] == 2
    assert report["nmse"] == float("inf")


@pytest.mark.parametrize("mode", ["teacher_forced", "open_loop"])
def test_horizon_one_sequence_loss_and_meta_gradient_equal_original(mode):
    model = ScalarModel()
    task = {
        "states": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64).reshape(1, 3, 1),
        "actions": torch.zeros(1, 2, 1, dtype=torch.float64),
    }
    support = transitions(task, 0, 1)
    parameters = adapt(model, support, 0.1, 3, create_graph=True)
    original = prediction_loss(model, parameters, support)
    extended = sequence_loss(model, parameters, sequence_pool(task, 0, 1, 1), mode)
    assert torch.equal(original, extended)
    before = torch.autograd.grad(original, model.weight, retain_graph=True)[0]
    after = torch.autograd.grad(extended, model.weight)[0]
    assert torch.equal(before, after)


def test_sequence_sampling_preserves_anchors_rng_and_episode_partition_boundaries():
    task = {
        "states": torch.arange(44.0).reshape(4, 11, 1),
        "actions": torch.arange(40.0).reshape(4, 10, 1),
    }
    flat = transitions(task, 2, 4)
    sequences = sequence_pool(task, 2, 4, 4)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    single, multi = sample_batch(flat, 12, rng_a), sample_batch(sequences, 12, rng_b)
    assert torch.equal(single[0], multi[0][:, 0])
    assert torch.equal(single[1], multi[1][:, 0])
    assert rng_a.integers(1000) == rng_b.integers(1000)
    states, actions, valid = sequences
    assert valid.sum().item() == 2 * (7 * 4 + 3 + 2 + 1)
    assert states[0, 0].item() == 22 and states[10, 0].item() == 33
    for index in range(20):
        length = min(4, 10 - index % 10)
        episode, step = 2 + index // 10, index % 10
        assert valid[index].tolist() == [j < length for j in range(4)]
        assert torch.equal(
            states[index, : length + 1], task["states"][episode, step : step + length + 1]
        )
        assert torch.equal(actions[index, :length], task["actions"][episode, step : step + length])


def test_multistep_meta_gradient_through_all_predictions_matches_analytic_derivative():
    model = ScalarModel()
    support = tuple(torch.tensor([[x]], dtype=torch.float64) for x in (1, 0, 2))
    parameters = adapt(model, support, 0.1, 1, create_graph=True)
    states = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float64).reshape(1, 4, 1)
    batch = (states, torch.zeros(1, 3, 1), torch.ones(1, 3, dtype=torch.bool))
    loss = sequence_loss(model, parameters, batch, "open_loop")
    w = 1.2
    expected_loss = sum((2 * w**t - (t + 2)) ** 2 for t in (1, 2, 3)) / 3
    expected_gradient = (
        sum(2 * (2 * w**t - (t + 2)) * 2 * t * w ** (t - 1) * 0.8 for t in (1, 2, 3)) / 3
    )
    assert loss.item() == pytest.approx(expected_loss)
    gradient = torch.autograd.grad(loss, model.weight)[0]
    assert gradient.item() == pytest.approx(expected_gradient)
    # Predictions use 2*w**t, never the intermediate true states 3 and 4.
    assert model.weight.item() == 1.0


@pytest.mark.parametrize("mode", ["teacher_forced", "open_loop"])
def test_sequence_loss_masks_padding_before_prediction_and_counts_only_valid_targets(mode):
    model = ScalarModel()
    states = torch.tensor(
        [[[1.0], [2.0], [3.0]], [[4.0], [5.0], [float("nan")]]], dtype=torch.float64
    )
    actions = torch.tensor([[[0.0], [0.0]], [[0.0], [float("nan")]]], dtype=torch.float64)
    valid = torch.tensor([[True, True], [True, False]])
    loss = sequence_loss(model, dict(model.named_parameters()), (states, actions, valid), mode)
    assert loss.item() == pytest.approx(1.0 if mode == "teacher_forced" else 2.0)
    assert torch.isfinite(torch.autograd.grad(loss, model.weight)[0])
