"""Train the 17-task arm, seal selection, then replay the retained diagnostic set."""

import argparse
import copy
import csv
import hashlib
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import torch

from .adaptation import adapt
from .boundary import (
    CONDITIONS,
    boundary_sources,
    matched_training_audit,
    source_manifest,
    validate_boundary,
    verify_historical,
    verify_new_seal,
)
from .cli import provenance
from .config import config_hash, load_config
from .context import independent_pool
from .context_run import target_config
from .data import file_hash, load_dataset
from .diversity import common_normalization, load_sources, train_condition, verify_source_pairing
from .diversity_run import checkpoint_hashes
from .evaluation import support_batch
from .identification_run import write_rows
from .revalidation import code_hashes, evaluate_snapshot, save_json
from .training import load_models


def evaluate(dataset, protocol, original, output, deadline, conditions=CONDITIONS):
    rows = []
    for condition in conditions:
        root = output if condition == "tasks17" else Path(protocol["retained_run"])
        for seed in protocol["training_seeds"]:
            models = load_models(root / condition / f"seed_{seed}", original, torch.device("cpu"))
            index = 0
            for split, tasks in dataset.items():
                for original_task in tasks:
                    for pool in protocol["support_pools"]:
                        task = independent_pool(original_task, pool)
                        for budget in protocol["budgets"]:
                            batch = support_batch(
                                task, 4, budget, protocol["support_seed"] + index * 1000 + pool
                            )
                            for method in ("maml", "finetune", "maml_frozen", "pooled_frozen"):
                                if time.monotonic() > deadline:
                                    raise TimeoutError("Boundary diagnostic exceeded stage budget")
                                model = models[
                                    "maml" if method.startswith("maml") else "pretrained"
                                ]
                                parameters = (
                                    adapt(model, batch, **protocol["adaptation"])
                                    if method in ("maml", "finetune")
                                    else OrderedDict(model.named_parameters())
                                )
                                rows.append(
                                    {
                                        "condition": condition,
                                        "seed": seed,
                                        "split": split,
                                        "environment": task["id"],
                                        "pool": pool,
                                        "budget": budget,
                                        "method": method,
                                        **evaluate_snapshot(model, parameters, task, batch, 4),
                                    }
                                )
                    index += 1
                print(f"Evaluated {condition} seed={seed} {split}", flush=True)
    return rows


def verify_replay(path, historical_path):
    keys = ("condition", "seed", "split", "environment", "pool", "budget", "method")

    def read(source):
        with source.open(newline="", encoding="utf-8") as handle:
            return {
                tuple(r[k] for k in keys): r
                for r in csv.DictReader(handle)
                if r["condition"] != "tasks17"
            }

    replay, historical = read(path), read(historical_path)
    assert len(replay) == len(historical) == 6048
    assert replay == historical, "Historical predictions did not reproduce exactly"
    return len(replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_boundary.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    retained = json.loads(Path(protocol["retained_protocol"]).read_text())
    original = load_config(protocol["reference_config"])
    validate_boundary(protocol, retained, original)
    historical = verify_historical(protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    metadata = provenance(protocol, {}, torch.device("cpu"))
    if metadata["git_dirty"] and not args.smoke:
        raise ValueError("Full stages require clean committed source")
    if args.smoke:
        assert args.stage == "train"
        protocol = copy.deepcopy(protocol)
        protocol.update(training_seeds=[0], support_pools=[0], budgets=[20])
        protocol["training"].update(iterations=8, validate_every=4)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    execution = code_hashes()
    data = Path(protocol["retained_data"])
    role = "validation" if args.stage == "train" else "test"
    config = target_config(retained, original, role)
    dataset, manifest = load_dataset(data / role, config, torch.device("cpu"))
    if args.smoke:
        dataset = {split: tasks[:1] for split, tasks in dataset.items()}
    metadata.update(
        stage=args.stage,
        smoke=args.smoke,
        execution_protocol=protocol,
        code_hashes=execution,
        historical=historical,
        data_manifest=manifest,
        interpretation="Development diagnostic on previously analyzed test tasks.",
    )
    if args.stage == "train":
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        if (args.output / "test_metrics.csv").exists():
            raise FileExistsError("Refusing to overwrite completed diagnostic evaluation")
        seal_path = args.output / "selection_seal.json"
        seal = json.loads(seal_path.read_text())
        verify_new_seal(seal, protocol, args.output)
        committed = subprocess.check_output(
            ["git", "show", "HEAD:results/cartpole_boundary_selection_v1/selection_seal.json"]
        )
        assert hashlib.sha256(committed).hexdigest() == file_hash(seal_path)
    save_json(args.output / f"{args.stage}_provenance.json", {**metadata, "status": "running"})
    if args.stage == "train":
        datasets = load_sources(data / "source", retained)
        metadata["paired_source_action_transitions"] = verify_source_pairing(datasets)
        tasks = boundary_sources(datasets)
        normalization = common_normalization(datasets)
        save_json(args.output / "source_manifest.json", source_manifest(protocol))
        rows = []
        for seed in protocol["training_seeds"]:
            rows.extend(
                train_condition(
                    tasks,
                    normalization,
                    dataset,
                    protocol,
                    "tasks17",
                    seed,
                    args.output / "tasks17" / f"seed_{seed}",
                    deadline,
                )
            )
        write_rows(args.output / "validation_metrics.csv", rows)
        seal = {
            "smoke": args.smoke,
            "protocol_hash": config_hash(protocol),
            "training_commit": metadata["git_commit"],
            "historical": historical,
            "checkpoint_hashes": checkpoint_hashes(args.output),
            "code_hashes": execution,
            "validation_metrics_sha256": file_hash(args.output / "validation_metrics.csv"),
        }
        save_json(args.output / "selection_seal.json", seal)
        if args.smoke:
            write_rows(
                args.output / "smoke_validation_metrics.csv",
                evaluate(dataset, protocol, original, args.output, deadline, ("tasks17",)),
            )
        else:
            save_json(
                args.output / "matched_checkpoints.json",
                matched_training_audit(args.output, protocol),
            )
    else:
        rows = evaluate(dataset, protocol, original, args.output, deadline)
        write_rows(args.output / "test_metrics.csv", rows)
        metadata["exact_historical_replay_rows"] = verify_replay(
            args.output / "test_metrics.csv", Path(protocol["retained_run"]) / "test_metrics.csv"
        )
        verify_new_seal(seal, protocol, args.output)
    assert historical == verify_historical(json.loads(args.protocol.read_text()))
    assert execution == code_hashes()
    metric_file = "validation_metrics.csv" if args.stage == "train" else "test_metrics.csv"
    save_json(
        args.output / f"{args.stage}_provenance.json",
        {
            **metadata,
            "status": "completed",
            "elapsed_seconds": time.monotonic() - started,
            "output_hashes": {metric_file: file_hash(args.output / metric_file)},
        },
    )
    print(f"Completed {args.stage}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
