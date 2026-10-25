"""Isolate budget changes from source data, model, loss, and optimizer changes."""

import copy
import json
from pathlib import Path

import pytest
import torch

from adaptive_world_models.reacher_budget import (
    prefix_audit,
    select_arms,
    train_budget,
    training_config,
    validate_protocol,
)
from adaptive_world_models.training import state_hash, train


def protocol():
    return json.loads(Path("configs/reacher_budget.json").read_text())


def test_only_training_budget_and_timeout_change():
    p = protocol()
    validate_protocol(p)
    old = json.loads(Path("configs/reacher_pilot.json").read_text())
    new = training_config(p)
    assert new["training"].pop("iterations") == 1500
    assert new["training"].pop("timeout_seconds") == 900
    old["training"].pop("iterations")
    old["training"].pop("timeout_seconds")
    assert old == new


def test_test_pairs_disjoint_from_source_validation_and_previous_test():
    p = protocol()
    history = json.loads(Path("configs/reacher_pilot.json").read_text())
    previous = json.loads(Path("configs/reacher_revalidation.json").read_text())
    pair = lambda tasks: {(t["shoulder_scale"], t["wrist_scale"]) for t in tasks}
    old = (
        history["source_tasks"]
        + history["validation_tasks"]
        + previous["validation_tasks"]
        + previous["test_tasks"]
    )
    assert not pair(p["test_tasks"]) & pair(old)


def test_budget_runner_matches_original_training_and_sample_stream(tmp_path):
    torch.set_num_threads(1)
    config = training_config(protocol())
    config["model"]["width"] = 8
    config["training"].update(iterations=4, validate_every=2, inner_steps=2, meta_batch_size=2)

    # Exercise both training paths with deterministic trajectories available in a fresh clone.
    def task(index):
        generator = torch.Generator().manual_seed(1401 + index)
        actions = torch.rand(12, 100, 2, generator=generator) * 2 - 1
        states = torch.empty(12, 101, 6)
        states[:, 0] = torch.randn(12, 6, generator=generator) * 0.5
        response = torch.randn(2, 6, generator=generator) * 0.1
        for step in range(100):
            states[:, step + 1] = 0.98 * states[:, step] + actions[:, step] @ response
        return {"id": f"fixture_{index}", "states": states, "actions": actions}

    dataset = {"train": [task(0), task(1)], "validation": [task(2), task(3)]}
    train(dataset, config, 3, tmp_path / "original", torch.device("cpu"))
    train_budget(dataset, config, 3, tmp_path / "budget")
    for method in ("maml", "pretrained"):
        original = torch.load(tmp_path / "original" / f"{method}.pt", weights_only=True)
        budget = torch.load(tmp_path / "budget" / f"{method}.pt", weights_only=True)
        assert state_hash(original["state_dict"]) == state_hash(budget["state_dict"])
        for key in (
            "final_state_sha256",
            "sample_stream_sha256",
            "best_iteration",
            "validation_score",
            "source_transition_draws",
            "outer_target_terms",
        ):
            assert original[key] == budget[key]
        assert (tmp_path / "budget" / "snapshots" / f"{method}_4.pt").exists()


def test_settings_selected_separately_by_arm_and_not_by_test_labels():
    p = protocol()
    cells = []
    for arm in ("updates300", "updates1500"):
        for method in ("maml", "finetune"):
            for k in (20, 100):
                for group in ("single", "composition", "ood"):
                    for candidate in ("zero", "lr0.01_s10"):
                        error = 0.5 if candidate == "lr0.01_s10" and arm == "updates1500" else 1.0
                        cells.append(
                            {
                                "arm": arm,
                                "method": method,
                                "budget": k,
                                "seed": 0,
                                "collection": 0,
                                "group": group,
                                "candidate": candidate,
                                "h100_nmse": error,
                                "h100_p95": error * 2,
                            }
                        )
    choices, _ = select_arms(cells, p)
    assert all(c["candidate"] == "zero" for c in choices["updates300"].values())
    assert all(c["candidate"] == "lr0.01_s10" for c in choices["updates1500"].values())
    changed = copy.deepcopy(p)
    changed["test_tasks"] = []
    assert choices == select_arms(cells, changed)[0]


def test_prefix_audit_rejects_different_weights(tmp_path):
    import hashlib

    from torch import nn

    model = nn.Linear(1, 1)
    reference = tmp_path / "maml.pt"
    torch.save({"final_state_sha256": "wrong"}, reference)
    with pytest.raises(AssertionError):
        prefix_audit(reference, model, model.state_dict(), 1, 0.0, hashlib.sha256(), 0, [])
