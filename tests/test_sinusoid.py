"""Checks that batching preserves the existing exact-MAML implementation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_world_models.adaptation import adapt, prediction_loss
from adaptive_world_models.sinusoid import (
    SineRegressor,
    adapt_tasks,
    adaptation_curve,
    batch,
    draw_tasks,
    load_evaluation,
    make_evaluation,
)


@pytest.mark.parametrize("steps", [1, 3])
def test_batched_adaptation_matches_existing_task_loops_and_meta_gradients(steps):
    torch.manual_seed(8)
    model = SineRegressor(7).double()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.1, 0.2)
    _, x, y = draw_tasks(np.random.default_rng(4), 3, 16)
    x, y = x.double(), y.double()
    support, query = batch(x[:, :10], y[:, :10]), batch(x[:, 10:], y[:, 10:])
    fast = adapt_tasks(model, support, 0.01, steps, create_graph=True)
    batched_loss = prediction_loss(model, fast, query)
    loop_losses = []
    for index in range(3):
        single = adapt(model, tuple(t[index] for t in support), 0.01, steps, create_graph=True)
        for name, value in single.items():
            torch.testing.assert_close(
                fast[name][index].reshape_as(value), value, rtol=1e-12, atol=1e-12
            )
        loop_losses.append(prediction_loss(model, single, tuple(t[index] for t in query)))
    loop_loss = torch.stack(loop_losses).mean()
    torch.testing.assert_close(batched_loss, loop_loss, rtol=1e-12, atol=1e-12)
    left = torch.autograd.grad(batched_loss, tuple(model.parameters()))
    right = torch.autograd.grad(loop_loss, tuple(model.parameters()))
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)


def test_sine_tasks_nested_supports_and_reserved_identities_are_separate(tmp_path):
    config = json.loads(
        (Path(__file__).parents[1] / "configs/sinusoid_reproduction.json").read_text()
    )
    manifest, reserved = make_evaluation(config, tmp_path / "data")
    validation, test = (load_evaluation(tmp_path / "data", s) for s in ("validation", "test"))
    assert set(map(tuple, validation["identities"].numpy())).isdisjoint(
        map(tuple, test["identities"].numpy())
    )
    assert len(reserved) == manifest["validation"]["tasks"] + manifest["test"]["tasks"]
    for tasks in (validation, test):
        for xs, xq in zip(tasks["support_x"], tasks["query_x"], strict=True):
            assert set(xs.flatten().tolist()).isdisjoint(xq.flatten().tolist())
        amplitude = tasks["identities"][:, 0, None, None]
        phase = tasks["identities"][:, 1, None, None]
        torch.testing.assert_close(
            tasks["support_y"].double(),
            amplitude * torch.sin(tasks["support_x"].double() - phase),
            atol=2e-6,
            rtol=2e-6,
        )
    rng = np.random.default_rng(5)
    identities, _, _ = draw_tasks(rng, 25, 20, forbidden=reserved)
    assert set(map(tuple, identities)).isdisjoint(reserved)


def test_sine_evaluation_reuses_core_loop_and_does_not_mutate_initialization():
    torch.manual_seed(0)
    model = SineRegressor(7)
    _, x, y = draw_tasks(np.random.default_rng(2), 3, 30)
    tasks = {
        "support_x": x[:, :20],
        "support_y": y[:, :20],
        "query_x": x[:, 20:],
        "query_y": y[:, 20:],
    }
    original = {k: v.clone() for k, v in model.state_dict().items()}
    curves = adaptation_curve(model, tasks, 5, 0.01, 3)
    for i in range(3):
        support, query = batch(x[i, :5], y[i, :5]), batch(x[i, 20:], y[i, 20:])
        fast = adapt(model, support, 0.01, 3)
        assert curves[i, 3] == pytest.approx(
            float(prediction_loss(model, fast, query).detach()), rel=1e-6
        )
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())
