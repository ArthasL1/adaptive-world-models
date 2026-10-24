"""Scientific invariants for matched adaptation selection with frozen checkpoints."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_world_models.adaptation import adapt
from adaptive_world_models.models import DynamicsModel
from adaptive_world_models.reacher_revalidation import (
    candidates,
    choose,
    parameter_path,
    summarize,
    validate_protocol,
)


def protocol():
    return json.loads(Path("configs/reacher_revalidation.json").read_text())


def test_new_task_pairs_are_disjoint_and_grouped():
    p = protocol()
    validate_protocol(p)
    broken = copy.deepcopy(p)
    broken["test_tasks"][0] = copy.deepcopy(broken["validation_tasks"][0])
    with pytest.raises(AssertionError):
        validate_protocol(broken)


def test_incremental_path_equals_independent_sgd_and_preserves_source():
    torch.manual_seed(17)
    norm = {
        "state_mean": torch.zeros(2),
        "state_std": torch.ones(2),
        "delta_mean": torch.zeros(2),
        "delta_std": torch.ones(2),
    }
    model = DynamicsModel(2, 1, 8, norm)
    batch = (torch.randn(20, 2), torch.randn(20, 1), torch.randn(20, 2))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    settings = candidates(protocol())
    path = parameter_path(model, batch, settings)
    for setting in settings:
        independent = adapt(model, batch, setting["learning_rate"], setting["steps"])
        assert all(torch.equal(v, path[setting["candidate"]][k]) for k, v in independent.items())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def selection_cells():
    return [
        {
            "seed": seed,
            "collection": collection,
            "group": group,
            "budget": budget,
            "method": method,
            "candidate": candidate,
            "h100_nmse": ratio,
            "h100_p95": 3 * ratio,
        }
        for seed in range(3)
        for collection in range(3)
        for group in ("single", "composition", "ood")
        for budget in (20, 100)
        for method in ("maml", "finetune")
        for candidate, ratio in (("zero", 1.0), ("lr0.001_s1", 0.8), ("lr0.1_s20", 0.5))
    ]


def test_selection_rejects_group_harm_and_shares_settings_across_seeds():
    rows = selection_cells()
    for row in rows:
        if row["candidate"] == "lr0.1_s20" and row["group"] == "single":
            row["h100_nmse"], row["h100_p95"] = 1.2, 3.6
    choices, scores = choose(rows, protocol())
    assert len(choices) == 4
    assert all(choice["candidate"] == "lr0.001_s1" for choice in choices.values())
    assert not any(r["eligible"] for r in scores if r["candidate"] == "lr0.1_s20")


def test_zero_update_can_win_and_ties_prefer_less_adaptation():
    rows = selection_cells()
    for row in rows:
        row["h100_nmse"], row["h100_p95"] = 1.0, 3.0
    choices, _ = choose(rows, protocol())
    assert all(c["candidate"] == "zero" for c in choices.values())
    for row in rows:
        if row["candidate"] != "zero":
            row["h100_p95"] *= 1.05
    choices, _ = choose(rows, protocol())
    assert all(c["steps"] == 0 for c in choices.values())


def test_tails_are_computed_before_averaging_collections_and_seeds():
    rows = []
    for seed in range(3):
        for collection in range(3):
            for task in range(2):
                value = float(1 + seed + collection + task)
                rows.append(
                    {
                        "seed": seed,
                        "collection": collection,
                        "group": "ood",
                        "budget": 20,
                        "method": "maml",
                        "candidate": "selected",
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
                        **{f"episode_h100_{e}": value for e in range(8)},
                    }
                )
    cells, seeds, summary = summarize(rows)
    assert len(cells) == 9 and len(seeds) == 3
    tail = next(r for r in summary if r["metric"] == "h100_p95")
    assert tail["mean"] == 4.0 and tail["sd"] == np.std([3.0, 4.0, 5.0], ddof=1)
