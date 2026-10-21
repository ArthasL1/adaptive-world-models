"""Scientific invariants for the support-only context baseline."""

from collections import OrderedDict

import numpy as np
import pytest
import torch

from adaptive_world_models.context import (
    ConditionedDynamics,
    ContextDynamics,
    independent_pool,
    shuffled_deltas,
)
from adaptive_world_models.context_run import balanced_score
from adaptive_world_models.evaluation import support_batch
from adaptive_world_models.stability import episode_errors


def model_and_batch():
    torch.manual_seed(12)
    normalization = {
        "state_mean": torch.zeros(5),
        "state_std": torch.ones(5),
        "delta_mean": torch.zeros(5),
        "delta_std": torch.ones(5),
    }
    model = ContextDynamics(normalization, width=8, encoder_width=4).double()
    states, actions = torch.randn(20, 5).double(), torch.randn(20, 1).double()
    return model, (states, actions, states + torch.randn(20, 5).double() * 0.1)


def test_context_is_permutation_invariant_but_sensitive_to_delta_pairing():
    model, batch = model_and_batch()
    permutation = torch.randperm(20)
    assert torch.allclose(model.encode(batch), model.encode(tuple(x[permutation] for x in batch)))
    assert not torch.allclose(
        model.encode(batch), model.encode(shuffled_deltas(batch, permutation))
    )
    shuffled = shuffled_deltas(batch, permutation)
    assert torch.allclose(shuffled[2] - shuffled[0], (batch[2] - batch[0])[permutation])


def test_encoder_receives_query_gradient_matching_finite_difference():
    model, batch = model_and_batch()
    states, actions, targets = batch

    def loss():
        return (model(states, actions, model.encode(batch)) - targets).square().mean()

    loss().backward()
    weight = model.encoder[0].weight
    analytic = weight.grad[0, 0].item()
    assert abs(analytic) > 1e-9
    with torch.no_grad():
        original = weight[0, 0].item()
        weight[0, 0] = original + 1e-5
        plus = loss().item()
        weight[0, 0] = original - 1e-5
        minus = loss().item()
        weight[0, 0] = original
    assert analytic == pytest.approx((plus - minus) / 2e-5, rel=1e-5, abs=1e-9)


def test_disabled_context_has_no_support_effect_or_encoder_gradient():
    model, batch = model_and_batch()
    z = model.encode(batch, False)
    assert torch.equal(z, torch.zeros_like(z))
    prediction = model(*batch[:2], z)
    other = model(*batch[:2], model.encode(tuple(x + 100 for x in batch), False))
    assert torch.equal(prediction, other)
    prediction.sum().backward()
    assert all(torch.count_nonzero(p.grad) == 0 for p in model.encoder.parameters())


def test_three_support_pools_are_disjoint_and_query_episodes_never_enter_support():
    task = {
        "id": "synthetic",
        "states": torch.arange(20.0).view(20, 1, 1).expand(20, 101, 5),
        "actions": torch.arange(20.0).view(20, 1, 1).expand(20, 100, 1),
    }
    for i in range(3):
        pooled = independent_pool(task, i)
        assert torch.equal(pooled["states"][4:], task["states"][12:])
        assert set(pooled["states"][:4, 0, 0].tolist()) == set(range(i * 4, i * 4 + 4))
        small, large = support_batch(pooled, 4, 20, 17), support_batch(pooled, 4, 200, 17)
        assert all(torch.equal(a, b[:20]) for a, b in zip(small, large, strict=True))
        assert large[0][:, 0].max() < 12


def test_open_loop_never_feeds_future_query_states_to_predictor():
    model, batch = model_and_batch()
    predictor = ConditionedDynamics(model, model.encode(batch))
    task = {"states": torch.randn(12, 101, 5).double(), "actions": torch.randn(12, 100, 1).double()}
    inputs = []
    handle = predictor.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].clone())
    )
    parameters = OrderedDict(predictor.named_parameters())
    episode_errors(predictor, parameters, task, 4, [10, 100])
    first = torch.stack(inputs)
    inputs.clear()
    task["states"][:, 1:] += 1000
    episode_errors(predictor, parameters, task, 4, [10, 100])
    handle.remove()
    assert torch.equal(first, torch.stack(inputs))


def test_validation_type_balance_and_test_rejection():
    rows = [{"split": "validation_single", "h10_nmse": 1.0}] * 6
    rows += [{"split": "validation_composition", "h10_nmse": 3.0}] * 8
    assert balanced_score(rows) == 2.0
    with pytest.raises(ValueError, match="validation-only"):
        balanced_score(rows + [{"split": "test_single", "h10_nmse": 0.0}])


def test_normalization_buffers_are_copied_and_never_fit_on_support():
    model, batch = model_and_batch()
    before = {name: value.clone() for name, value in model.named_buffers()}
    model.encode(tuple(x * 100 for x in batch))
    assert all(torch.equal(before[n], b) for n, b in model.named_buffers())
    assert np.isfinite(model.encode(batch).detach().numpy()).all()
