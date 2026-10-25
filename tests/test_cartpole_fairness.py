"""Fairness-control invariants independent of observed experiment outcomes."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_world_models.cartpole_fairness import METHODS, select
from adaptive_world_models.cartpole_fairness import test_config as config_for_test
from adaptive_world_models.data import sample_batch
from adaptive_world_models.diversity import sample_source, task_schedule
from adaptive_world_models.reacher_revalidation import candidates


def protocol():
    return json.loads(Path("configs/cartpole_fairness.json").read_text())


def test_only_source_batch_count_changes_and_draw_totals_match():
    p = protocol()
    original = json.loads(Path("configs/cartpole_diversity.json").read_text())["training"]
    matched = {**original, "pooled_batch_size": 164}
    assert {k for k in original if original[k] != matched[k]} == {"pooled_batch_size"}
    assert matched["iterations"] * matched["meta_batch_size"] * 164 == p["source_draws"]["maml"]
    assert original["iterations"] * 4 * 96 == p["source_draws"]["pooled96"]
    task = {
        "parent": 2,
        "child": 0,
        "support_episodes": 12,
        "states": torch.arange(24 * 51 * 5).reshape(24, 51, 5).float(),
        "actions": torch.ones(24, 50, 1),
    }
    for settings, count in ((original, 96), (matched, 164)):
        support, batch = sample_source(task, "pretrained", settings, 0, 1)
        assert support is None and all(len(x) == count for x in batch)
    assert task_schedule(0, 1, 4) == task_schedule(0, 1, 4)


def rows():
    p = protocol()
    result = []
    for method in METHODS:
        for budget in p["budgets"]:
            for group in ("single", "composition", "ood"):
                for candidate in candidates(p):
                    value = 1.0 if candidate["candidate"] == "zero" else 0.8
                    result.append(
                        {
                            "role": "validation",
                            "method": method,
                            "budget": budget,
                            "group": group,
                            "seed": 0,
                            "collection": 0,
                            "environment": group,
                            "candidate": candidate["candidate"],
                            **{
                                m: value
                                for m in (
                                    "teacher_nmse",
                                    "h1_nmse",
                                    "h10_nmse",
                                    "h50_nmse",
                                    "h100_nmse",
                                    "rollout_auc",
                                )
                            },
                            **{f"episode_h100_{i}": value for i in range(8)},
                        }
                    )
    return result


def test_selection_rejects_test_rows_missing_candidates_and_duplicates():
    p, values = protocol(), rows()
    choices, _ = select(values, p)
    assert len(choices) == 6
    assert all(c["candidate"] == "lr0.001_s1" for c in choices.values())
    changed = copy.deepcopy(values)
    changed[0]["role"] = "test"
    for invalid in (changed, values[1:], values + values[:1]):
        with pytest.raises(ValueError):
            select(invalid, p)


def test_group_guard_can_select_no_adaptation():
    p, values = protocol(), rows()
    for row in values:
        if row["candidate"] != "zero":
            for i in range(8):
                row[f"episode_h100_{i}"] = 5.0
    choices, _ = select(values, p)
    assert all(c["candidate"] == "zero" for c in choices.values())


def test_new_target_geometry_counts_and_nested_support_sampling():
    p = protocol()
    config = config_for_test(p, 0)
    assert [len(x) for x in config["environments"].values()] == [8, 12, 8]
    for split, tasks in config["environments"].items():
        for task in tasks:
            a, b = task["actuator_scale"], task["damping_addition"]
            if split.endswith("single"):
                assert (a == 1) != (b == 0.05)
                assert 0.6 <= a <= 1.4 and 0 <= b <= 0.2
            elif split.endswith("composition"):
                assert a != 1 and b != 0.05 and 0.6 <= a <= 1.4 and 0 <= b <= 0.2
            else:
                assert a < 0.6 or a > 1.4 or b > 0.2
    batch = (torch.arange(400)[:, None],) * 3
    small = sample_batch(batch, 20, np.random.default_rng(123), nested=True)
    large = sample_batch(batch, 100, np.random.default_rng(123), nested=True)
    assert all(torch.equal(a, b[:20]) for a, b in zip(small, large, strict=True))
