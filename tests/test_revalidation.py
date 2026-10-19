"""Protect validation-only selection and the sealed independent-test boundary."""

import copy
import json
from pathlib import Path

import pytest

from adaptive_world_models.config import config_hash
from adaptive_world_models.data import file_hash
from adaptive_world_models.revalidation import (
    audit_history,
    choose_settings,
    validate_protocol,
    verify_seal,
)


def protocol_and_source():
    root = Path(__file__).parents[1]
    protocol = json.loads((root / "configs/cartpole_revalidation.json").read_text())
    source = json.loads((root / protocol["source_config"]).read_text())
    return protocol, source


def test_fresh_parameters_and_random_streams_are_disjoint():
    protocol, source = protocol_and_source()
    validate_protocol(protocol, source)
    modified = copy.deepcopy(protocol)
    modified["test_environments"]["test_single"][0] = source["environments"]["train"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_protocol(modified, source)


def test_historical_smoke_streams_and_task_pairs_cannot_enter_final_test(tmp_path, monkeypatch):
    protocol, source = protocol_and_source()
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "data" / "old_smoke"
    directory.mkdir(parents=True)
    path = directory / "manifest.json"
    record = {"actuator_scale": 1.0, "damping_addition": 0.05, "state_shape": [12, 101, 5]}
    manifest = {"collection_seed": protocol["test_collection_seed"], "files": [record]}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="historical episode stream"):
        audit_history(protocol, source, "test")
    manifest["collection_seed"] = 123
    record.update(protocol["test_environments"]["test_single"][0])
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="historical dataset"):
        audit_history(protocol, source, "test")
    modified = copy.deepcopy(protocol)
    modified["test_collection_seed"] = modified["validation_collection_seed"]
    with pytest.raises(ValueError, match="streams overlap"):
        validate_protocol(modified, source)


def test_selector_separates_resampling_and_composition_with_equal_type_weights():
    rows = []
    for rate, steps, single, combination in (
        (0.1, 20, [0, 10], 10),
        (0.01, 5, [3, 3], 10),
        (0.05, 1, [4, 4], 0),
    ):
        for draw in (0, 1):
            rows.append(
                {
                    "split": "validation_single",
                    "support_resample": draw,
                    "learning_rate": rate,
                    "steps": steps,
                    "h10_nmse": single[draw],
                }
            )
            for _ in range(3):
                rows.append(
                    {
                        "split": "validation_composition",
                        "support_resample": draw,
                        "learning_rate": rate,
                        "steps": steps,
                        "h10_nmse": combination,
                    }
                )
    selected = choose_settings(rows)
    assert selected["single_draw"]["learning_rate"] == 0.1
    assert selected["single_repeated"]["learning_rate"] == 0.01
    assert selected["balanced_repeated"]["learning_rate"] == 0.05
    assert selected["balanced_repeated"]["validation_h10_nmse"] == 2.0
    rows[0]["split"] = "test_single"
    with pytest.raises(ValueError, match="Test data"):
        choose_settings(rows)


def test_selection_seal_rejects_modified_sources_or_validation_records(tmp_path):
    protocol, _ = protocol_and_source()
    metrics, manifest = tmp_path / "metrics.csv", tmp_path / "manifest.json"
    metrics.write_text("h10_nmse\n0.1\n")
    manifest.write_text("{}")
    seal = {
        "smoke": False,
        "protocol_hash": config_hash(protocol),
        "checkpoint_hashes": {"model": "original"},
        "code_hashes": {"code": "original"},
        "validation_metrics_sha256": file_hash(metrics),
        "validation_manifest_sha256": file_hash(manifest),
    }
    verify_seal(seal, protocol, seal["checkpoint_hashes"], seal["code_hashes"], metrics, manifest)
    with pytest.raises(ValueError, match="models or execution code"):
        verify_seal(seal, protocol, {"model": "changed"}, seal["code_hashes"], metrics, manifest)
    modified = copy.deepcopy(protocol)
    modified["updates"].append(30)
    with pytest.raises(ValueError, match="Protocol changed"):
        verify_seal(
            seal, modified, seal["checkpoint_hashes"], seal["code_hashes"], metrics, manifest
        )
    metrics.write_text("h10_nmse\n0.01\n")
    with pytest.raises(ValueError, match="records changed"):
        verify_seal(
            seal, protocol, seal["checkpoint_hashes"], seal["code_hashes"], metrics, manifest
        )
