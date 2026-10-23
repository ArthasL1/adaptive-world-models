"""Scientific controls for endpoint restriction and sealed strength selection."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_world_models.conservative import (
    METRICS,
    choose_strength,
    collection_config,
    displacement_norm,
    shrink_parameters,
    validate_protocol,
    verify_selection,
)
from adaptive_world_models.models import DynamicsModel
from adaptive_world_models.replication import streams
from adaptive_world_models.training import state_hash


def test_exact_endpoints_and_linear_norm_bound():
    initial = OrderedDict(a=torch.tensor([1e6, -0.0001, 1.5]), b=torch.tensor([3.0]))
    adapted = OrderedDict(a=torch.tensor([2.0, 3.0, -0.5]), b=torch.tensor([7.0]))
    for fraction in (0, 0.1, 0.25, 0.5, 0.75, 1):
        chosen = shrink_parameters(initial, adapted, fraction)
        assert np.isclose(
            displacement_norm(initial, chosen),
            fraction * displacement_norm(initial, adapted),
            rtol=1e-6,
        )
        if fraction in (0, 1):
            reference = initial if fraction == 0 else adapted
            assert all(torch.equal(chosen[k], reference[k]) for k in chosen)
        assert all(chosen[k].data_ptr() != initial[k].data_ptr() for k in chosen)


def test_source_state_and_normalization_remain_unchanged():
    model = DynamicsModel(
        2,
        1,
        4,
        {
            "state_mean": torch.zeros(2),
            "state_std": torch.ones(2),
            "delta_mean": torch.zeros(2),
            "delta_std": torch.ones(2),
        },
    )
    initial = OrderedDict(model.named_parameters())
    before = state_hash(model.state_dict())
    adapted = OrderedDict((k, v + 1) for k, v in initial.items())
    chosen = shrink_parameters(initial, adapted, 0.25)
    chosen[next(iter(chosen))].zero_()
    assert before == state_hash(model.state_dict())
    assert not set(chosen) & dict(model.named_buffers()).keys()


def synthetic_rows(error=None):
    rows = []
    for seed in range(3):
        for collection in range(2):
            for split in ("validation_single", "validation_composition", "validation_ood"):
                for fraction in (0, 0.5, 1):
                    values = np.full(8, {0: 2.0, 0.5: 0.6, 1: 1.0}[fraction])
                    if error is not None:
                        values = error(seed, fraction)
                    rows.append(
                        {
                            "seed": seed,
                            "collection": collection,
                            "split": split,
                            "environment": split + "_task",
                            "method": "maml",
                            "budget": 20,
                            "variant": "candidate",
                            "strength": fraction,
                            **{k: float(values.mean()) for k in METRICS},
                            **{f"episode_h100_{i}": float(v) for i, v in enumerate(values)},
                        }
                    )
    return rows


def test_one_shared_strength_across_seeds_and_no_test_selection():
    rows = synthetic_rows(
        lambda seed, a: np.full(8, 2 if a == 0 else 1 if a == 1 else 1.1 if seed == 1 else 0.2)
    )
    selected, _ = choose_strength(rows, [0, 0.5, 1])
    assert set(selected) == {"maml:20"}
    assert selected["maml:20"]["strength"] == 0.5
    rows[0]["split"] = "test_ood"
    with pytest.raises(ValueError, match="Only validation"):
        choose_strength(rows, [0, 0.5, 1])


def test_maximum_guard_rejects_low_mean_with_bad_extreme():
    rows = synthetic_rows(
        lambda _, a: (
            np.full(8, 6.0 if a == 0 else 5.0) if a != 0.5 else np.array([20.0] + [0.01] * 7)
        )
    )
    selected, scores = choose_strength(rows, [0, 0.5, 1])
    assert selected["maml:20"]["strength"] == 1
    assert all(r["maximum_guard_passed"] == 0 for r in scores if r["strength"] == 0.5)


def test_missing_or_duplicate_validation_outcomes_are_rejected():
    rows = synthetic_rows()
    with pytest.raises(ValueError, match="Missing"):
        choose_strength(rows[:-1], [0, 0.5, 1])
    with pytest.raises(ValueError, match="Duplicate"):
        choose_strength(rows + [rows[0]], [0, 0.5, 1])


def test_disjoint_tasks_and_collection_streams():
    protocol = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/cartpole_conservative.json").read_text()
    )
    validate_protocol(protocol)
    seen = set()
    for stage in ("validation", "test"):
        for collection in range(3):
            current = streams(collection_config(protocol, stage, collection))
            assert not seen & current
            seen |= current
    assert len(seen) == (18 + 28) * 3 * 12
    for collection in range(2):
        assert not seen & streams(collection_config(protocol, "validation", collection, True))


def test_smoke_cannot_authorize_independent_test(tmp_path):
    with pytest.raises(ValueError, match="Smoke"):
        verify_selection({"smoke": True}, {}, tmp_path, tmp_path)
    for fraction in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            shrink_parameters({}, {}, fraction)
