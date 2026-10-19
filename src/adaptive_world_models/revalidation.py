"""Frozen-checkpoint adaptation selection, followed by a sealed fresh-task test."""

import argparse
import copy
import csv
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .config import config_hash, load_config
from .data import collect, file_hash, load_dataset, transitions
from .evaluation import rollout_errors, support_batch
from .stability import describe_errors, episode_errors
from .training import load_models, state_hash

STRATEGIES = ("legacy_fixed", "single_draw", "single_repeated", "balanced_repeated", "frozen")
METHODS = ("maml", "pretrained")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8", newline="\n")


def finite_error(value):
    return float(value) if np.isfinite(value) else float("inf")


def source_hashes(directory):
    return {
        p.relative_to(directory).as_posix(): file_hash(p) for p in directory.glob("seed_*/*.pt")
    }


def code_hashes():
    return {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}


def validate_protocol(protocol, source):
    old = {
        (e["actuator_scale"], e["damping_addition"])
        for group in source["environments"].values()
        for e in group
    }
    names, pairs = set(), set(old)
    for section in ("validation_environments", "test_environments"):
        for group in protocol[section].values():
            for e in group:
                pair = (e["actuator_scale"], e["damping_addition"])
                if e["id"] in names or pair in pairs:
                    raise ValueError("New task identities overlap another split or historical task")
                if pair[0] <= 0 or pair[1] < 0:
                    raise ValueError("Invalid physical parameters")
                names.add(e["id"])
                pairs.add(pair)
    episode_sets = []
    for role in ("validation", "test"):
        count = sum(map(len, protocol[f"{role}_environments"].values()))
        episode_sets.append(
            {
                protocol[f"{role}_collection_seed"] + i * 10000 + j
                for i in range(count)
                for j in range(source["data"]["episodes_per_environment"])
            }
        )
    old_seeds = {
        source["data"]["seed"] + i * 10000 + j
        for i in range(sum(map(len, source["environments"].values())))
        for j in range(source["data"]["episodes_per_environment"])
    }
    if episode_sets[0] & episode_sets[1] or any(s & old_seeds for s in episode_sets):
        raise ValueError("New trajectory random streams overlap")
    if set(protocol["validation_environments"]) != {"validation_single", "validation_composition"}:
        raise ValueError("Unexpected validation groups")
    if set(protocol["test_environments"]) != {"test_single", "test_composition", "test_ood"}:
        raise ValueError("Unexpected test groups")
    if protocol["selection_horizon"] != 10 or protocol["selection_window"] != 20:
        raise ValueError("The primary evaluation objective must remain H10/window20")
    if max(protocol["budgets"]) > source["data"]["support_episodes"] * source["data"]["steps"]:
        raise ValueError("Support budget exceeds available transitions")


def collection_config(protocol, source, role):
    return {
        "domain": source["domain"],
        "task": source["task"],
        "data": {**source["data"], "seed": protocol[f"{role}_collection_seed"]},
        "environments": protocol[f"{role}_environments"],
    }


def support_seed(protocol, role, environment_index, draw):
    return protocol[f"{role}_support_seed"] + 1000 * environment_index + draw


def audit_history(protocol, source, role):
    """Reject reused episode streams, including validation-only smoke collections."""
    specifications = [e for group in protocol[f"{role}_environments"].values() for e in group]
    new_seeds = {
        protocol[f"{role}_collection_seed"] + i * 10000 + j
        for i in range(len(specifications))
        for j in range(source["data"]["episodes_per_environment"])
    }
    new_pairs = {(e["actuator_scale"], e["damping_addition"]) for e in specifications}
    records = {}
    for path in sorted(Path("data").rglob("manifest.json")):
        manifest = json.loads(path.read_text())
        if "collection_seed" not in manifest:
            continue
        previous = {
            manifest["collection_seed"] + i * 10000 + j
            for i, record in enumerate(manifest["files"])
            for j in range(record["state_shape"][0])
        }
        if new_seeds & previous:
            raise ValueError(f"Reused historical episode stream: {path}")
        if role == "test":
            old_pairs = {(e["actuator_scale"], e["damping_addition"]) for e in manifest["files"]}
            if new_pairs & old_pairs:
                raise ValueError(f"Test task appeared in a historical dataset: {path}")
        records[path.as_posix()] = file_hash(path)
    return records


def choose_settings(rows):
    """Select within a method/seed/budget using validation groups only."""
    if any(not r["split"].startswith("validation_") for r in rows):
        raise ValueError("Test data cannot enter adaptation selection")
    result = {}
    for strategy in ("single_draw", "single_repeated", "balanced_repeated"):
        grouped = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if strategy != "balanced_repeated" and r["split"] != "validation_single":
                continue
            if strategy == "single_draw" and int(r["support_resample"]) != 0:
                continue
            grouped[float(r["learning_rate"]), int(r["steps"])][r["split"]].append(
                float(r["h10_nmse"])
            )
        candidates = []
        expected = 2 if strategy == "balanced_repeated" else 1
        for (rate, steps), groups in grouped.items():
            if len(groups) != expected:
                raise ValueError("Missing validation group for candidate")
            # Each shift type has equal weight, despite unequal environment counts.
            score = float(np.mean([np.mean(values) for values in groups.values()]))
            candidates.append((score, steps, rate))
        score, steps, rate = min(candidates)
        if not np.isfinite(score):
            raise FloatingPointError("Every validation candidate is nonfinite")
        result[strategy] = {"learning_rate": rate, "steps": steps, "validation_h10_nmse": score}
    return result


def validation_records(model, task, support, support_episodes, protocol):
    initial = OrderedDict(model.named_parameters())
    base = rollout_errors(model, initial, task, support_episodes, [10], 20, window_horizon=20)[10]
    yield {"learning_rate": 0.0, "steps": 0, "h10_nmse": finite_error(base)}
    for rate in protocol["learning_rates"]:
        parameters = initial
        for step in range(1, max(protocol["updates"]) + 1):
            parameters = adapt(model, support, rate, 1, parameters=parameters)
            if step in protocol["updates"]:
                error = rollout_errors(
                    model, parameters, task, support_episodes, [10], 20, window_horizon=20
                )[10]
                yield {"learning_rate": rate, "steps": step, "h10_nmse": finite_error(error)}


def evaluate_snapshot(model, parameters, task, support, support_episodes):
    primary = rollout_errors(
        model, parameters, task, support_episodes, [1, 5, 10, 20], 20, window_horizon=20
    )
    long = episode_errors(model, parameters, task, support_episodes, [10, 50, 100])
    tail = describe_errors(long[100], 1.0)
    query = transitions(task, support_episodes, len(task["states"]))
    with torch.no_grad():
        losses = {
            "support_delta_mse": finite_error(prediction_loss(model, parameters, support).item()),
            "query_delta_mse": finite_error(prediction_loss(model, parameters, query).item()),
        }
    return {
        **losses,
        **{f"h{h}_nmse": finite_error(value) for h, value in primary.items()},
        "start_h10_nmse": finite_error(np.mean(long[10])),
        "h50_nmse": finite_error(np.mean(long[50])),
        "h100_nmse": tail["nmse"],
        "h100_p95": tail["p95_nmse"],
        "h100_max": tail["max_nmse"],
        "h100_nonfinite": tail["nonfinite_episodes"],
        "h100_exceedances": tail["episodes_above_threshold"],
        **{f"episode_h100_{i}": finite_error(v) for i, v in enumerate(long[100])},
    }


def verify_seal(
    seal, protocol, checkpoint_hashes, execution_hashes, validation_path, manifest_path
):
    if seal["smoke"]:
        raise ValueError("A smoke selection cannot authorize test evaluation")
    if seal["protocol_hash"] != config_hash(protocol):
        raise ValueError("Protocol changed after validation selection")
    if seal["checkpoint_hashes"] != checkpoint_hashes or seal["code_hashes"] != execution_hashes:
        raise ValueError("Source models or execution code changed after selection")
    if seal["validation_metrics_sha256"] != file_hash(validation_path):
        raise ValueError("Validation records changed after selection")
    if seal["validation_manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("Validation dataset manifest changed after selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_revalidation.json"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_revalidation_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    source = load_config(protocol["source_config"])
    validate_protocol(protocol, source)
    checkpoints = Path(protocol["source_checkpoints"])
    original = json.loads((checkpoints / "provenance.json").read_text())
    if original["status"] != "completed" or original["config"] != source:
        raise ValueError("Checkpoint source does not match the fixed training configuration")
    if args.smoke:
        if args.stage != "validation":
            raise ValueError("Smoke execution cannot access test tasks")
        protocol = copy.deepcopy(protocol)
        protocol.update(
            training_seeds=[0],
            budgets=[100],
            support_resamples=[0],
            learning_rates=[0.01, 0.1],
            updates=[0, 1, 5],
        )
        protocol["validation_environments"] = {
            k: v[:1] for k, v in protocol["validation_environments"].items()
        }
        protocol["validation_collection_seed"] += 50000000
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before, execution_hashes = source_hashes(checkpoints), code_hashes()
    metadata = provenance(protocol, {}, torch.device("cpu"))
    if metadata["git_dirty"] and not args.smoke:
        raise ValueError("Full stages require a clean committed source checkout")
    metadata.update(
        stage=args.stage,
        smoke=args.smoke,
        checkpoint_hashes=before,
        code_hashes=execution_hashes,
        source_provenance_sha256=file_hash(checkpoints / "provenance.json"),
    )
    seal_path = args.output / "selection_seal.json"
    if args.stage == "validation":
        if args.output.exists() or (args.data / "test").exists():
            raise FileExistsError("Validation needs a fresh run with no generated test data")
        args.output.mkdir(parents=True)
    else:
        seal = json.loads(seal_path.read_text())
        validation_metadata = json.loads((args.output / "validation/provenance.json").read_text())
        if validation_metadata["status"] != "completed" or validation_metadata["git_dirty"]:
            raise ValueError("Test stage requires a completed clean validation run")
        verify_seal(
            seal,
            protocol,
            before,
            execution_hashes,
            args.output / "validation_metrics.csv",
            args.data / "validation/manifest.json",
        )
        metadata["selection_seal_sha256"] = file_hash(seal_path)
    stage_dir = args.output / args.stage
    stage_dir.mkdir()
    meta_path = stage_dir / "provenance.json"
    save_json(meta_path, metadata)
    started = time.monotonic()
    try:
        metadata["historical_dataset_audit"] = audit_history(protocol, source, args.stage)
        config = collection_config(protocol, source, args.stage)
        collect(config, args.data / args.stage)
        dataset, manifest = load_dataset(args.data / args.stage, config, torch.device("cpu"))
        metadata["data_manifest"] = manifest
        save_json(meta_path, metadata)
        selections, writer = {}, None
        metric_path = args.output / f"{args.stage}_metrics.csv"
        with metric_path.open("w", encoding="utf-8", newline="") as handle:
            for seed in protocol["training_seeds"]:
                models = load_models(checkpoints / f"seed_{seed}", source, torch.device("cpu"))
                selections[str(seed)] = {}
                for method in METHODS:
                    model = models[method]
                    original_state = state_hash(model.state_dict())
                    selection_rows = defaultdict(list)
                    index = 0
                    for split, tasks in dataset.items():
                        for task in tasks:
                            for budget in protocol["budgets"]:
                                for draw in protocol["support_resamples"]:
                                    if time.monotonic() - started > protocol["timeout_seconds"]:
                                        raise TimeoutError(
                                            "Revalidation stage exceeded the fixed timeout"
                                        )
                                    sample_seed = support_seed(protocol, args.stage, index, draw)
                                    sup_eps = source["data"]["support_episodes"]
                                    support = support_batch(task, sup_eps, budget, sample_seed)
                                    identity = {
                                        "seed": seed,
                                        "method": method,
                                        "split": split,
                                        "environment": task["id"],
                                        "budget": budget,
                                        "support_resample": draw,
                                        "support_seed": sample_seed,
                                    }
                                    if args.stage == "validation":
                                        records = [
                                            {**identity, **r}
                                            for r in validation_records(
                                                model, task, support, sup_eps, protocol
                                            )
                                        ]
                                        selection_rows[budget].extend(records)
                                    else:
                                        chosen = seal["selections"][str(seed)][method][str(budget)]
                                        settings = {
                                            "legacy_fixed": protocol["legacy_adaptation"],
                                            **chosen,
                                            "frozen": {"learning_rate": 0.0, "steps": 0},
                                        }
                                        records, cache = [], {}
                                        for strategy in STRATEGIES:
                                            value = settings[strategy]
                                            rate, steps = value["learning_rate"], value["steps"]
                                            key = (rate, steps)
                                            if key not in cache:
                                                parameters = adapt(model, support, rate, steps)
                                                cache[key] = evaluate_snapshot(
                                                    model, parameters, task, support, sup_eps
                                                )
                                            records.append(
                                                {
                                                    **identity,
                                                    "strategy": strategy,
                                                    "learning_rate": rate,
                                                    "steps": steps,
                                                    **cache[key],
                                                }
                                            )
                                    for record in records:
                                        if writer is None:
                                            writer = csv.DictWriter(handle, fieldnames=list(record))
                                            writer.writeheader()
                                        writer.writerow(record)
                            handle.flush()
                            print(
                                f"{args.stage} seed={seed} method={method} {split}/{task['id']}",
                                flush=True,
                            )
                            index += 1
                    if args.stage == "validation":
                        selections[str(seed)][method] = {
                            str(k): choose_settings(v) for k, v in selection_rows.items()
                        }
                    if state_hash(model.state_dict()) != original_state:
                        raise AssertionError("Evaluation mutated the source initialization")
        if source_hashes(checkpoints) != before or code_hashes() != execution_hashes:
            raise AssertionError("Source checkpoint or execution code changed during evaluation")
        if args.stage == "validation":
            save_json(
                seal_path,
                {
                    "protocol_hash": config_hash(protocol),
                    "checkpoint_hashes": before,
                    "code_hashes": execution_hashes,
                    "validation_metrics_sha256": file_hash(metric_path),
                    "validation_manifest_sha256": file_hash(args.data / "validation/manifest.json"),
                    "smoke": args.smoke,
                    "selections": selections,
                },
            )
        elif file_hash(seal_path) != metadata["selection_seal_sha256"]:
            raise AssertionError("Selection seal changed during the independent test")
        metadata.update(status="completed", metrics_sha256=file_hash(metric_path))
    except Exception as error:
        metadata.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        save_json(meta_path, metadata)


if __name__ == "__main__":
    main()
