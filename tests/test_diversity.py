"""Controls needed to interpret a fixed-data task-diversity contrast."""

import copy
import json
from pathlib import Path

import pytest
import torch

from adaptive_world_models.data import fit_normalization
from adaptive_world_models.diversity import (
    common_normalization,
    historical_audit,
    sample_source,
    source_layout,
    task_schedule,
    validate_protocol,
    verify_source_pairing,
)
from adaptive_world_models.diversity_run import verify_seal

ROOT = Path(__file__).resolve().parents[1]


def protocol():
    return json.loads((ROOT / "configs/cartpole_diversity.json").read_text())


def test_equal_data_partition_reset_coverage_and_parent_mass():
    config = protocol()
    for condition, count in (("tasks9", 9), ("tasks25", 25)):
        rows = source_layout(config, condition)
        assert len(rows) == count
        assert sum(len(r["slots"]) * 50 for r in rows) == 10800
        assert sum(r["support_episodes"] * 50 for r in rows) == 5400
        for r in rows:
            cutoff = r["support_episodes"]
            support, query = r["slots"][:cutoff], r["slots"][cutoff:]
            assert not set(support) & set(query)
            assert {i % 4 for i in support} == {i % 4 for i in query} == set(range(4))
        for parent in range(9):
            assert sorted(s for r in rows if r["parent"] == parent for s in r["slots"]) == list(
                range(24)
            )


def test_same_ranges_weighted_means_and_no_joint_factor_source_tasks():
    config = protocol()
    original = json.loads((ROOT / config["reference_config"]).read_text())
    validate_protocol(config, original)
    for key in ("actuator_scale", "damping_addition"):
        rows = [source_layout(config, c) for c in ("tasks9", "tasks25")]
        assert min(r[key] for r in rows[0]) == min(r[key] for r in rows[1])
        assert max(r[key] for r in rows[0]) == max(r[key] for r in rows[1])
        means = [sum(r[key] * len(r["slots"]) for r in group) / 216 for group in rows]
        assert means[0] == pytest.approx(means[1], abs=1e-12)
    assert all(r["actuator_scale"] == 1 or r["damping_addition"] == 0.05 for r in rows[1])


def test_target_overlap_and_training_setting_changes_are_rejected():
    config = protocol()
    original = json.loads((ROOT / config["reference_config"]).read_text())
    changed = copy.deepcopy(config)
    changed["training"]["inner_steps"] = 1
    with pytest.raises(AssertionError):
        validate_protocol(changed, original)
    changed = copy.deepcopy(config)
    changed["test_environments"]["test_single"][0].update(
        actuator_scale=0.63, damping_addition=0.05
    )
    with pytest.raises(AssertionError):
        validate_protocol(changed, original)


def test_task_schedule_is_shared_and_uses_distinct_parents():
    first = [task_schedule(1, i, 4) for i in range(1, 100)]
    assert first == [task_schedule(1, i, 4) for i in range(1, 100)]
    assert first != [task_schedule(2, i, 4) for i in range(1, 100)]
    for batch in first:
        assert len({p for p, c in batch}) == 4
        assert all(0 <= p < 9 and 0 <= c < 3 and (p != 0 or c == 0) for p, c in batch)


def synthetic_sources(config):
    torch.manual_seed(42)
    parents = [
        {"states": torch.randn(24, 51, 5), "actions": torch.randn(24, 50, 1)} for _ in range(9)
    ]
    return {
        condition: [
            {
                **{k: r[k] for k in ("id", "parent", "child", "support_episodes")},
                **{k: parents[r["parent"]][k][r["slots"]].clone() for k in ("states", "actions")},
            }
            for r in source_layout(config, condition)
        ]
        for condition in ("tasks9", "tasks25")
    }


def test_common_normalization_uses_only_shared_source_transitions():
    data = synthetic_sources(protocol())
    norm = common_normalization(data)
    expected = fit_normalization([t for t in data["tasks25"] if t["child"] == 0])
    assert all(torch.equal(norm[k], expected[k]) for k in norm)
    for task in data["tasks25"]:
        if task["child"] != 0:
            task["states"] += 10000
    assert all(torch.equal(norm[k], common_normalization(data)[k]) for k in norm)
    data["tasks25"][0]["states"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="calibration"):
        common_normalization(data)


def test_all_source_actions_and_initial_states_are_paired():
    data = synthetic_sources(protocol())
    assert verify_source_pairing(data) == 10800
    dense = next(t for t in data["tasks25"] if t["child"] == 1)
    dense["actions"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="action streams"):
        verify_source_pairing(data)
    dense["actions"][0, 0, 0] -= 1
    dense["states"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="initial states"):
        verify_source_pairing(data)


def test_fixed_support_query_draw_counts_and_episode_separation():
    config = protocol()
    for episodes, cutoff in ((24, 12), (8, 4)):
        task = {
            "parent": 1,
            "support_episodes": cutoff,
            "states": torch.arange(float(episodes)).view(-1, 1, 1).expand(-1, 51, 5),
            "actions": torch.zeros(episodes, 50, 1),
        }
        support, query = sample_source(task, "maml", config["training"], 0, 1)
        assert len(support[0]) == 100 and len(query[0]) == 64
        assert support[0][:, 0].max() < cutoff <= query[0][:, 0].min()
        assert not set(support[0][:, 0].tolist()) & set(query[0][:, 0].tolist())
        assert sample_source(task, "pretrained", config["training"], 0, 1)[1][0].shape[0] == 96


def test_history_audit_reads_explicit_episode_identities(tmp_path, monkeypatch):
    directory = tmp_path / "data/example"
    directory.mkdir(parents=True)
    manifest = {
        "collection_seed": 10,
        "files": [
            {
                "state_shape": [2, 51, 5],
                "actuator_scale": 1.0,
                "damping_addition": 0.05,
                "episode_seeds": [42, 73],
            }
        ],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="trajectory"):
        historical_audit({73})
    assert len(historical_audit({10})) == 1
    with pytest.raises(ValueError, match="target pair"):
        historical_audit(set(), {(1.0, 0.05)})


def test_seal_rejects_smoke_and_protocol_changes_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="cannot authorize"):
        verify_seal({"smoke": True}, {}, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="cannot authorize"):
        verify_seal({"smoke": False, "protocol_hash": "changed"}, {}, tmp_path, tmp_path)
