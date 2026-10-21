"""Integrity checks for the boundary-preserving source mixture."""

import copy
import json
from pathlib import Path

import pytest
import torch

from adaptive_world_models.boundary import (
    PRESERVED,
    SPLIT,
    boundary_layout,
    boundary_sources,
    validate_boundary,
)
from adaptive_world_models.diversity import common_normalization, sample_source, source_layout

ROOT = Path(__file__).resolve().parents[1]


def protocol():
    return json.loads((ROOT / "configs/cartpole_boundary.json").read_text())


def sources():
    generators = [
        {
            "states": torch.arange(24.0).reshape(-1, 1, 1).expand(-1, 51, 5).clone(),
            "actions": torch.zeros(24, 50, 1),
        }
        for _ in range(9)
    ]
    return {
        condition: [
            {
                **{k: r[k] for k in ("id", "parent", "child", "support_episodes")},
                **{
                    k: generators[r["parent"]][k][r["slots"]].clone() for k in ("states", "actions")
                },
            }
            for r in source_layout(protocol(), condition)
        ]
        for condition in ("tasks9", "tasks25")
    }


def test_seventeen_tasks_preserve_boundary_mass_and_episode_slots():
    layout = boundary_layout(protocol())
    assert len(layout) == 17
    for parent in range(9):
        rows = [r for r in layout if r["parent"] == parent]
        assert len(rows) == (1 if parent in PRESERVED else 3)
        assert sorted(s for r in rows for s in r["slots"]) == list(range(24))
        support = [s for r in rows for s in r["slots"][: r["support_episodes"]]]
        query = [s for r in rows for s in r["slots"][r["support_episodes"] :]]
        assert sorted(support) == list(range(12))
        assert sorted(query) == list(range(12, 24))
    for key in ("actuator_scale", "damping_addition"):
        old = sum(r[key] * len(r["slots"]) for r in source_layout(protocol(), "tasks9"))
        assert sum(r[key] * len(r["slots"]) for r in layout) == pytest.approx(old)


def test_source_mixture_reuses_exact_tensors_and_shared_normalization_data():
    data = sources()
    selected = boundary_sources(data)
    for task in selected:
        arm = "tasks9" if task["parent"] in PRESERVED else "tasks25"
        assert any(task is t for t in data[arm])
    norm = common_normalization(data)
    for task in data["tasks25"]:
        if task["child"] == 0:
            anchor = next(t for t in selected if t["parent"] == task["parent"] and t["child"] == 0)
            slots = (
                list(range(4)) + list(range(12, 16))
                if task["parent"] in PRESERVED and task["parent"] != 0
                else list(range(len(task["states"])))
            )
            assert torch.equal(anchor["states"][slots], task["states"])
    assert all(torch.isfinite(v).all() for v in norm.values())


def test_mixed_task_supports_never_use_query_episodes():
    config = protocol()
    for task in boundary_sources(sources()):
        support, query = sample_source(task, "maml", config["training"], 2, 7)
        assert len(support[0]) == 100 and len(query[0]) == 64
        assert support[0][:, 0].max() < 12 <= query[0][:, 0].min()


@pytest.mark.parametrize(
    "key,value", [("split_parents", [1, 2, 3, 4]), ("budgets", [20]), ("support_seed", 1)]
)
def test_unplanned_protocol_changes_fail(key, value):
    config = protocol()
    retained = json.loads((ROOT / config["retained_protocol"]).read_text())
    original = json.loads((ROOT / config["reference_config"]).read_text())
    validate_boundary(config, retained, original)
    altered = copy.deepcopy(config)
    altered[key] = value
    with pytest.raises(ValueError, match="mixture"):
        validate_boundary(altered, retained, original)


def test_child_resolution_covers_mixed_and_historical_layouts():
    data = sources()
    data["tasks17"] = boundary_sources(data)
    for condition, tasks in data.items():
        lookup = {(t["parent"], t["child"]): t for t in tasks}
        for parent in range(9):
            for child in range(3):
                actual = lookup.get((parent, child), lookup[parent, 0])
                split = parent != 0 and (
                    condition == "tasks25" or (condition == "tasks17" and parent in SPLIT)
                )
                assert actual["parent"] == parent
                assert actual["child"] == (child if split else 0)
