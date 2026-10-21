"""Boundary-preserving task diversity using the sealed, retained episode bank."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch

from .config import config_hash
from .data import file_hash
from .diversity import source_layout, validate_protocol
from .diversity_run import checkpoint_hashes, input_hashes
from .revalidation import code_hashes

PRESERVED = (0, 1, 4, 5, 8)
SPLIT = (2, 3, 6, 7)
CONDITIONS = ("tasks9", "tasks17", "tasks25")
OLD_LOOKUP = 'task = task_lookup[parent, child if condition == "tasks25" else 0]'
NEW_LOOKUP = "task = task_lookup.get((parent, child), task_lookup[parent, 0])"


def boundary_layout(protocol):
    low = source_layout(protocol, "tasks9")
    high = source_layout(protocol, "tasks25")
    return sorted(
        [r for r in low if r["parent"] in PRESERVED] + [r for r in high if r["parent"] in SPLIT],
        key=lambda r: (r["parent"], r["child"]),
    )


def boundary_sources(datasets):
    """Select original tensor objects without simulating or relabeling episodes."""
    result = sorted(
        [t for t in datasets["tasks9"] if t["parent"] in PRESERVED]
        + [t for t in datasets["tasks25"] if t["parent"] in SPLIT],
        key=lambda t: (t["parent"], t["child"]),
    )
    assert len(result) == 17
    assert sum(t["actions"].numel() for t in result) == 10800
    assert sum(t["support_episodes"] * 50 for t in result) == 5400
    return result


def validate_boundary(protocol, retained, original):
    validate_protocol(retained, original)
    expected = {
        **retained,
        "experiment": "cartpole_boundary_v1",
        "conditions": list(CONDITIONS),
        "preserved_parents": list(PRESERVED),
        "split_parents": list(SPLIT),
        "retained_protocol": "configs/cartpole_diversity.json",
        "retained_data": "data/cartpole_diversity_v1",
        "retained_run": "outputs/cartpole_diversity_v1",
        "retained_selection": "results/cartpole_diversity_selection_v1",
        "retained_results": "results/cartpole_diversity_v1",
        "retained_commit": "c59f1adec46f7af02390365ba30080fe0845656d",
        "interpretation": "Development diagnostic on previously analyzed test tasks.",
    }
    if protocol != expected:
        raise ValueError("Only the predefined boundary-preserving source mixture may change")


def verify_historical(protocol):
    """Verify historical source at its commit, and permit exactly one lookup refactor.

    The historical seal remains unchanged. Its exact all-file equality is not
    applicable to this new experiment, whose added modules have a separate seal.
    """
    old = json.loads(Path(protocol["retained_protocol"]).read_text())
    run, data = Path(protocol["retained_run"]), Path(protocol["retained_data"])
    seal_path = run / "selection_seal.json"
    seal = json.loads(seal_path.read_text())
    archived = Path(protocol["retained_selection"]) / "selection_seal.json"
    assert archived.read_bytes() == seal_path.read_bytes()
    assert seal["protocol_hash"] == config_hash(old) and not seal["smoke"]
    assert seal["checkpoint_hashes"] == checkpoint_hashes(run)
    assert seal["input_hashes"] == input_hashes(data)
    assert seal["validation_metrics_sha256"] == file_hash(run / "validation_metrics.csv")
    current = code_hashes()
    for name, digest in seal["code_hashes"].items():
        raw = subprocess.check_output(
            ["git", "show", f"{seal['training_commit']}:src/adaptive_world_models/{name}"]
        )
        assert hashlib.sha256(raw).hexdigest() == digest, name
        if name == "diversity.py":
            text = raw.decode()
            assert text.count(OLD_LOOKUP) == 1
            expected = text.replace(OLD_LOOKUP, NEW_LOOKUP).encode()
            assert hashlib.sha256(expected).hexdigest() == current[name], name
        else:
            assert current[name] == digest, name
    test_provenance = json.loads((run / "test_provenance.json").read_text())
    # Pin every retained result archive and its original raw metrics to the
    # published commit, rather than trusting mutable local provenance alone.
    for key in ("retained_results", "retained_selection"):
        root = Path(protocol[key])
        committed = subprocess.check_output(
            ["git", "show", f"{protocol['retained_commit']}:{root.as_posix()}/archive_hashes.json"]
        )
        for name, digest in json.loads(committed).items():
            assert file_hash(root / name) == digest, name
    result_root = Path(protocol["retained_results"])
    assert json.loads((result_root / "test_provenance.json").read_text()) == test_provenance
    originals = json.loads((result_root / "original_file_hashes.json").read_text())
    for name, digest in originals.items():
        assert file_hash(Path(name)) == digest, name
    # load_dataset checks each retained target file against the archived manifest.
    return {
        "selection_seal_sha256": file_hash(seal_path),
        "checkpoint_hashes": checkpoint_hashes(run),
        "input_hashes": input_hashes(data),
        "test_manifest_sha256": file_hash(data / "test/manifest.json"),
        "test_metrics_sha256": file_hash(run / "test_metrics.csv"),
        "historical_code_hashes": seal["code_hashes"],
        "allowed_training_change": "Generalize child lookup; absent children map to parent anchor.",
        "archive_commit": protocol["retained_commit"],
    }


def source_manifest(protocol):
    data = Path(protocol["retained_data"])
    records = []
    for row in boundary_layout(protocol):
        condition = "tasks9" if row["parent"] in PRESERVED else "tasks25"
        path = data / "source" / condition / f"{row['id']}.npz"
        records.append(
            {
                **row,
                "retained_condition": condition,
                "path": path.as_posix(),
                "sha256": file_hash(path),
            }
        )
    return {
        "condition": "tasks17",
        "transitions": 10800,
        "support_transitions": 5400,
        "query_transitions": 5400,
        "episodes": 216,
        "steps": 50,
        "files": records,
    }


def verify_new_seal(seal, protocol, output):
    assert not seal["smoke"]
    assert seal["protocol_hash"] == config_hash(protocol)
    assert seal["checkpoint_hashes"] == checkpoint_hashes(output)
    assert seal["code_hashes"] == code_hashes()
    assert seal["historical"] == verify_historical(protocol)
    assert seal["validation_metrics_sha256"] == file_hash(output / "validation_metrics.csv")


def matched_training_audit(output, protocol):
    records = []
    for seed in protocol["training_seeds"]:
        matched = []
        for condition in CONDITIONS:
            root = output if condition == "tasks17" else Path(protocol["retained_run"])
            for method in ("maml", "pretrained"):
                checkpoint = torch.load(
                    root / condition / f"seed_{seed}" / f"{method}.pt", weights_only=True
                )
                checkpoint.pop("state_dict")
                assert checkpoint["unique_source_transitions"] == 10800
                assert checkpoint["source_transition_draws"] == (
                    984000 if method == "maml" else 576000
                )
                assert checkpoint["outer_target_terms"] == (384000 if method == "maml" else 576000)
                assert checkpoint["parameter_count"] == 4933
                matched.append(checkpoint)
        for key in ("initial_state_sha256", "normalization_sha256", "task_schedule_sha256"):
            assert len({r[key] for r in matched}) == 1, key
        records.extend(matched)
    return records
