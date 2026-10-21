"""Train a paired source-diversity contrast, seal validation, then test new tasks."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import torch

from .adaptation import adapt
from .cli import provenance
from .config import config_hash, load_config
from .context import independent_pool
from .context_run import target_config
from .data import collect, file_hash, load_dataset
from .diversity import (
    CONDITIONS,
    collect_sources,
    common_normalization,
    historical_audit,
    load_sources,
    train_condition,
    validate_protocol,
    verify_source_pairing,
)
from .evaluation import support_batch
from .identification_run import write_rows
from .revalidation import code_hashes, evaluate_snapshot, save_json, source_hashes
from .training import load_models


def checkpoint_hashes(output):
    return {
        p.relative_to(output).as_posix(): file_hash(p)
        for p in sorted(output.glob("tasks*/seed_*/*.pt"))
    }


def input_hashes(data):
    return {
        p.relative_to(data).as_posix(): file_hash(p)
        for folder in ("source", "validation")
        for p in sorted((data / folder).rglob("*"))
        if p.is_file()
    }


def verify_seal(seal, protocol, output, data):
    if seal["smoke"] or seal["protocol_hash"] != config_hash(protocol):
        raise ValueError("Smoke or altered protocol cannot authorize independent evaluation")
    if seal["checkpoint_hashes"] != checkpoint_hashes(output):
        raise ValueError("Source checkpoints changed after selection")
    if seal["input_hashes"] != input_hashes(data):
        raise ValueError("Source or validation data changed after selection")
    if seal["code_hashes"] != code_hashes():
        raise ValueError("Execution code changed after selection")
    if seal["validation_metrics_sha256"] != file_hash(output / "validation_metrics.csv"):
        raise ValueError("Validation records changed after selection")


def evaluate(dataset, protocol, original, output, deadline):
    rows = []
    for condition in CONDITIONS:
        for seed in protocol["training_seeds"]:
            models = load_models(output / condition / f"seed_{seed}", original, torch.device("cpu"))
            index = 0
            for split, tasks in dataset.items():
                for original_task in tasks:
                    for pool in protocol["support_pools"]:
                        task = independent_pool(original_task, pool)
                        for budget in protocol["budgets"]:
                            sample_seed = protocol["support_seed"] + index * 1000 + pool
                            batch = support_batch(task, 4, budget, sample_seed)
                            for method in ("maml", "finetune", "maml_frozen", "pooled_frozen"):
                                if time.monotonic() > deadline:
                                    raise TimeoutError("Diversity evaluation exceeded stage budget")
                                model = models[
                                    "maml" if method.startswith("maml") else "pretrained"
                                ]
                                parameters = (
                                    adapt(model, batch, **protocol["adaptation"])
                                    if method in ("maml", "finetune")
                                    else OrderedDict(model.named_parameters())
                                )
                                metrics = evaluate_snapshot(model, parameters, task, batch, 4)
                                rows.append(
                                    {
                                        "condition": condition,
                                        "seed": seed,
                                        "split": split,
                                        "environment": task["id"],
                                        "pool": pool,
                                        "budget": budget,
                                        "method": method,
                                        **metrics,
                                    }
                                )
                    index += 1
                print(f"Evaluated {condition} seed={seed} {split}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_diversity.json"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_diversity_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    original = load_config(protocol["reference_config"])
    validate_protocol(protocol, original)
    if args.smoke:
        if args.stage != "train":
            raise ValueError("Smoke cannot access independent test tasks")
        protocol.update(
            training_seeds=[0],
            support_pools=[0],
            budgets=[20],
            source_collection_seed=340100101,
            validation_collection_seed=360100101,
        )
        protocol["training"].update(iterations=8, validate_every=4)
        protocol["validation_environments"] = {
            "validation_single": [
                {"id": "smoke_d_gain", "actuator_scale": 0.721, "damping_addition": 0.05}
            ],
            "validation_composition": [
                {"id": "smoke_d_combo", "actuator_scale": 1.181, "damping_addition": 0.121}
            ],
        }
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    metadata = provenance(protocol, {}, torch.device("cpu"))
    if metadata["git_dirty"] and not args.smoke:
        raise ValueError("Full stages require clean committed source")
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    execution = code_hashes()
    reference_checkpoints = Path(protocol["reference_checkpoints"])
    reference_hashes = source_hashes(reference_checkpoints)
    role = "validation" if args.stage == "train" else "test"
    if args.stage == "train":
        args.output.mkdir(parents=True, exist_ok=False)
        manifests, source_history = collect_sources(protocol, original, args.data / "source")
        metadata.update(source_manifests=manifests, source_history=source_history)
    else:
        seal = json.loads((args.output / "selection_seal.json").read_text())
        verify_seal(seal, protocol, args.output, args.data)
        relative = "results/cartpole_diversity_selection_v1/selection_seal.json"
        committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"])
        if hashlib.sha256(committed).hexdigest() != file_hash(args.output / "selection_seal.json"):
            raise ValueError("Selection seal must be committed before independent testing")
    targets = [s for group in protocol[f"{role}_environments"].values() for s in group]
    streams = {
        protocol[f"{role}_collection_seed"] + i * 10000 + j
        for i in range(len(targets))
        for j in range(20)
    }
    pairs = {(s["actuator_scale"], s["damping_addition"]) for s in targets}
    history = historical_audit(streams, pairs)
    config = target_config(protocol, original, role)
    manifest = collect(config, args.data / role)
    dataset, _ = load_dataset(args.data / role, config, torch.device("cpu"))
    metadata.update(
        stage=args.stage,
        smoke=args.smoke,
        code_hashes=execution,
        reference_checkpoint_hashes=reference_hashes,
        history=history,
        data_manifest=manifest,
        interpretation="Fixed-data task diversity; descriptive three-seed experiment.",
    )
    save_json(args.output / f"{args.stage}_provenance.json", {**metadata, "status": "running"})
    if args.stage == "train":
        datasets = load_sources(args.data / "source", protocol)
        metadata["paired_source_action_transitions"] = verify_source_pairing(datasets)
        normalization = common_normalization(datasets)
        before_inputs = input_hashes(args.data)
        rows = []
        for condition in CONDITIONS:
            for seed in protocol["training_seeds"]:
                rows.extend(
                    train_condition(
                        datasets[condition],
                        normalization,
                        dataset,
                        protocol,
                        condition,
                        seed,
                        args.output / condition / f"seed_{seed}",
                        deadline,
                    )
                )
        if before_inputs != input_hashes(args.data):
            raise ValueError("Input data changed during training")
        write_rows(args.output / "validation_metrics.csv", rows)
        seal = {
            "smoke": args.smoke,
            "protocol_hash": config_hash(protocol),
            "training_commit": metadata["git_commit"],
            "checkpoint_hashes": checkpoint_hashes(args.output),
            "input_hashes": before_inputs,
            "code_hashes": execution,
            "validation_metrics_sha256": file_hash(args.output / "validation_metrics.csv"),
        }
        save_json(args.output / "selection_seal.json", seal)
        if args.smoke:
            write_rows(
                args.output / "smoke_validation_metrics.csv",
                evaluate(dataset, protocol, original, args.output, deadline),
            )
    else:
        rows = evaluate(dataset, protocol, original, args.output, deadline)
        write_rows(args.output / "test_metrics.csv", rows)
        verify_seal(seal, protocol, args.output, args.data)
    if execution != code_hashes() or reference_hashes != source_hashes(reference_checkpoints):
        raise ValueError("Code or historical checkpoints changed during execution")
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
    print(f"Completed {args.stage}: {len(rows)} records", flush=True)


if __name__ == "__main__":
    main()
