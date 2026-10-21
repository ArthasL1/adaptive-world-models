"""Train support-context controls, seal selection, then evaluate fresh tasks."""

import argparse
import copy
import hashlib
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt
from .cli import provenance
from .config import config_hash, load_config
from .context import ConditionedDynamics, ContextDynamics, independent_pool, shuffled_deltas
from .data import collect, file_hash, fit_normalization, load_dataset, sample_batch, transitions
from .evaluation import rollout_errors, support_batch
from .identification_run import write_rows
from .revalidation import code_hashes, evaluate_snapshot, save_json, source_hashes
from .training import load_models, state_hash


def balanced_score(rows):
    groups = defaultdict(list)
    for row in rows:
        if not row["split"].startswith("validation_"):
            raise ValueError("Checkpoint selection requires validation-only data")
        groups[row["split"]].append(row["h10_nmse"])
    if set(groups) != {"validation_single", "validation_composition"}:
        raise ValueError("Missing validation type")
    return float(np.mean([np.mean(x) for x in groups.values()]))


def target_config(protocol, source, role):
    return {
        "domain": source["domain"],
        "task": source["task"],
        "data": {
            **source["data"],
            "episodes_per_environment": 20,
            "support_episodes": 12,
            "seed": protocol[f"{role}_collection_seed"],
        },
        "environments": protocol[f"{role}_environments"],
    }


def audit(protocol, role, smoke=False):
    """Check all historical manifests before collecting a new role."""
    specs = [e for group in protocol[f"{role}_environments"].values() for e in group]
    pairs = {(e["actuator_scale"], e["damping_addition"]) for e in specs}
    if len(pairs) != len(specs):
        raise ValueError("Repeated target task")
    streams = {
        protocol[f"{role}_collection_seed"] + i * 10000 + j
        for i in range(len(specs))
        for j in range(20)
    }
    records = {}
    for path in sorted(Path("data").rglob("manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "collection_seed" not in manifest:
            continue
        old = {
            manifest["collection_seed"] + i * 10000 + j
            for i, e in enumerate(manifest["files"])
            for j in range(e["state_shape"][0])
        }
        if streams & old:
            raise ValueError(f"Historical collection stream reused: {path}")
        previous_pairs = {(e["actuator_scale"], e["damping_addition"]) for e in manifest["files"]}
        if pairs & previous_pairs and not smoke:
            raise ValueError(f"Historical task reused: {path}")
        records[path.as_posix()] = file_hash(path)
    return records


def validation_cases(dataset, protocol):
    cases = []
    index = 0
    for split, tasks in dataset.items():
        for original in tasks:
            for pool in protocol["support_pools"]:
                task = independent_pool(original, pool)
                batch = support_batch(task, 4, 100, protocol["support_seed"] + index * 1000 + pool)
                cases.append((split, task, pool, batch))
            index += 1
    return cases


@torch.no_grad()
def validate(model, cases, enabled):
    rows = []
    for split, task, pool, batch in cases:
        conditioned = ConditionedDynamics(model, model.encode(batch, enabled))
        error = rollout_errors(
            conditioned,
            OrderedDict(conditioned.named_parameters()),
            task,
            4,
            [10],
            20,
            window_horizon=20,
        )[10]
        rows.append({"split": split, "environment": task["id"], "pool": pool, "h10_nmse": error})
    return balanced_score(rows), rows


def train_pair(dataset, validation, protocol, source, seed, output, deadline):
    torch.manual_seed(seed)
    initial = ContextDynamics(fit_normalization(dataset["train"]), **protocol["model"])
    models = {name: copy.deepcopy(initial) for name in ("context", "no_context")}
    settings = source["training"]
    support_pools = [transitions(t, 0, 4) for t in dataset["train"]]
    query_pools = [transitions(t, 4, len(t["states"])) for t in dataset["train"]]
    cases = validation_cases(validation, protocol)
    records = []
    output.mkdir(parents=True)
    for method, model in models.items():
        started = time.monotonic()
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
        digest = hashlib.sha256()
        best, best_iteration, best_state = float("inf"), None, None
        initial_hash = state_hash(model.state_dict())
        with (output / f"{method}_training.jsonl").open("w", encoding="utf-8") as log:
            for iteration in range(1, protocol["iterations"] + 1):
                if time.monotonic() > deadline:
                    raise TimeoutError("Context training exceeded its bounded stage")
                optimizer.zero_grad()
                indices = rng.choice(len(support_pools), settings["meta_batch_size"], replace=False)
                losses = []
                for index in indices:
                    digest.update(int(index).to_bytes(4, "little"))
                    support = sample_batch(
                        support_pools[index],
                        settings["support_size"],
                        rng,
                        nested=settings["nested_support"],
                    )
                    query = sample_batch(query_pools[index], settings["query_size"], rng)
                    for tensor in (*support, *query[:2]):
                        digest.update(tensor.numpy().tobytes())
                    context = model.encode(support, method == "context")
                    prediction = model(*query[:2], context)
                    loss = ((prediction - query[2]) / model.delta_std).square().mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite context training loss")
                    (loss / len(indices)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if (
                    iteration % protocol["validate_every"] == 0
                    or iteration == protocol["iterations"]
                ):
                    score, rows = validate(model, cases, method == "context")
                    records.extend(
                        {"seed": seed, "method": method, "iteration": iteration, **r} for r in rows
                    )
                    record = {
                        "iteration": iteration,
                        "loss": float(np.mean(losses)),
                        "validation_h10_nmse": score,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    if score < best:
                        best, best_iteration, best_state = (
                            score,
                            iteration,
                            copy.deepcopy(model.state_dict()),
                        )
                    if iteration % 250 == 0 or iteration == protocol["iterations"]:
                        print(f"{method} seed={seed} step={iteration} H10={score:.6f}", flush=True)
        if best_state is None:
            raise FloatingPointError("No finite validation checkpoint")
        matched = None
        if not protocol.get("smoke", False):
            old = torch.load(
                Path(protocol["source_checkpoints"]) / f"seed_{seed}/maml.pt", weights_only=True
            )
            matched = digest.hexdigest() == old["sample_stream_sha256"]
            if not matched:
                raise ValueError("Context training draws differ from the original MAML stream")
        torch.save(
            {
                "state_dict": best_state,
                "seed": seed,
                "method": method,
                "initial_state_sha256": initial_hash,
                "selected_state_sha256": state_hash(best_state),
                "best_iteration": best_iteration,
                "validation_h10_nmse": best,
                "elapsed_seconds": time.monotonic() - started,
                "sample_stream_sha256": digest.hexdigest(),
                "matches_original_maml_stream": matched,
                "source_transition_draws": protocol["iterations"]
                * settings["meta_batch_size"]
                * (settings["support_size"] + settings["query_size"]),
                "outer_target_terms": protocol["iterations"]
                * settings["meta_batch_size"]
                * settings["query_size"],
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "decoder_parameter_count": sum(p.numel() for p in model.network.parameters()),
            },
            output / f"{method}.pt",
        )
    return records


def load_context(path, protocol):
    checkpoint = torch.load(path, weights_only=True)
    state = checkpoint["state_dict"]
    norm = {key: state[key] for key in ("state_mean", "state_std", "delta_mean", "delta_std")}
    model = ContextDynamics(norm, **protocol["model"])
    model.load_state_dict(state)
    return model


def verify_seal(seal, protocol, output, data, originals):
    if seal["smoke"] or seal["protocol_hash"] != config_hash(protocol):
        raise ValueError("Smoke or altered protocol cannot authorize test evaluation")
    if seal["source_checkpoints"] != source_hashes(originals):
        raise ValueError("Source checkpoints changed")
    if seal["context_checkpoints"] != source_hashes(output):
        raise ValueError("Selected context checkpoints changed")
    if seal["code_hashes"] != code_hashes():
        raise ValueError("Execution code changed after selection")
    if seal["validation_metrics_sha256"] != file_hash(output / "validation_metrics.csv"):
        raise ValueError("Validation records changed")
    if seal["validation_manifest_sha256"] != file_hash(data / "validation/manifest.json"):
        raise ValueError("Validation data changed")


def evaluate(dataset, protocol, source, output, deadline):
    rows = []
    for seed in protocol["training_seeds"]:
        old = load_models(
            Path(protocol["source_checkpoints"]) / f"seed_{seed}", source, torch.device("cpu")
        )
        learned = {
            m: load_context(output / f"seed_{seed}/{m}.pt", protocol)
            for m in ("context", "no_context")
        }
        index = 0
        for split, tasks in dataset.items():
            for original in tasks:
                for pool in protocol["support_pools"]:
                    task = independent_pool(original, pool)
                    for budget in protocol["budgets"]:
                        sample_seed = protocol["support_seed"] + index * 1000 + pool
                        batch = support_batch(task, 4, budget, sample_seed)
                        permutation = np.random.default_rng(sample_seed + 10000000).permutation(
                            budget
                        )
                        for method in protocol["methods"]:
                            if time.monotonic() > deadline:
                                raise TimeoutError("Context evaluation exceeded its bounded stage")
                            z = None
                            if method in (
                                "context",
                                "no_context",
                                "context_zero",
                                "context_shuffled",
                            ):
                                base = learned[
                                    "no_context" if method == "no_context" else "context"
                                ]
                                encoded = (
                                    shuffled_deltas(batch, permutation)
                                    if method == "context_shuffled"
                                    else batch
                                )
                                with torch.no_grad():
                                    z = base.encode(
                                        encoded, method not in ("no_context", "context_zero")
                                    )
                                model = ConditionedDynamics(base, z)
                                parameters = OrderedDict(model.named_parameters())
                            else:
                                model = old["maml" if method.startswith("maml") else "pretrained"]
                                parameters = (
                                    adapt(model, batch, **protocol["adaptation"])
                                    if method in ("maml", "finetune")
                                    else OrderedDict(model.named_parameters())
                                )
                            metrics = evaluate_snapshot(model, parameters, task, batch, 4)
                            rows.append(
                                {
                                    "seed": seed,
                                    "split": split,
                                    "environment": task["id"],
                                    "pool": pool,
                                    "budget": budget,
                                    "method": method,
                                    "z0": float(z[0]) if z is not None else "",
                                    "z1": float(z[1]) if z is not None else "",
                                    **metrics,
                                }
                            )
                print(f"Evaluated seed={seed} {split}/{original['id']}", flush=True)
                index += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_context.json"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_context_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    source = load_config(protocol["source_config"])
    if args.smoke:
        if args.stage != "train":
            raise ValueError("Smoke cannot access test data")
        protocol.update(smoke=True, training_seeds=[0], iterations=10, validate_every=5)
        protocol["validation_collection_seed"] = 260100101
        protocol["validation_environments"] = {
            "validation_single": [
                {"id": "smoke_c_gain", "actuator_scale": 0.713, "damping_addition": 0.05}
            ],
            "validation_composition": [
                {"id": "smoke_c_combo", "actuator_scale": 1.173, "damping_addition": 0.113}
            ],
        }
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    role = "validation" if args.stage == "train" else "test"
    original = Path(protocol["source_checkpoints"])
    before, execution = source_hashes(original), code_hashes()
    metadata = provenance(protocol, {}, torch.device("cpu"))
    if metadata["git_dirty"] and not args.smoke:
        raise ValueError("Full stages require a clean committed source checkout")
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    if args.stage == "train":
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        seal = json.loads((args.output / "selection_seal.json").read_text())
        verify_seal(seal, protocol, args.output, args.data, original)
        # A separate commit containing the selection seal must precede fresh test collection.
        import subprocess

        relative = "results/cartpole_context_selection_v1/selection_seal.json"
        published = subprocess.check_output(["git", "show", f"HEAD:{relative}"])
        if hashlib.sha256(published).hexdigest() != file_hash(args.output / "selection_seal.json"):
            raise ValueError("Selection seal has not been committed before test")
    history = audit(protocol, role, args.smoke)
    config = target_config(protocol, source, role)
    manifest = collect(config, args.data / role)
    dataset, _ = load_dataset(args.data / role, config, torch.device("cpu"))
    metadata.update(
        stage=args.stage,
        smoke=args.smoke,
        source_checkpoints=before,
        code_hashes=execution,
        data_manifest=manifest,
        history=history,
        interpretation="Bounded support-context comparison; three descriptive training seeds.",
    )
    save_json(args.output / f"{args.stage}_provenance.json", {**metadata, "status": "running"})
    if args.stage == "train":
        training_data, source_manifest = load_dataset(
            Path(protocol["source_data"]), source, torch.device("cpu")
        )
        source_provenance = json.loads((original / "provenance.json").read_text())
        if (
            source_provenance["config"] != source
            or source_provenance["data_manifest"]["files"] != source_manifest["files"]
        ):
            raise ValueError("Original source configuration or data changed")
        metadata["source_manifest_sha256"] = file_hash(
            Path(protocol["source_data"]) / "manifest.json"
        )
        rows = []
        for seed in protocol["training_seeds"]:
            rows.extend(
                train_pair(
                    training_data,
                    dataset,
                    protocol,
                    source,
                    seed,
                    args.output / f"seed_{seed}",
                    deadline,
                )
            )
        write_rows(args.output / "validation_metrics.csv", rows)
        seal = {
            "smoke": args.smoke,
            "protocol_hash": config_hash(protocol),
            "source_checkpoints": before,
            "context_checkpoints": source_hashes(args.output),
            "code_hashes": execution,
            "training_commit": metadata["git_commit"],
            "validation_metrics_sha256": file_hash(args.output / "validation_metrics.csv"),
            "validation_manifest_sha256": file_hash(args.data / "validation/manifest.json"),
        }
        save_json(args.output / "selection_seal.json", seal)
        if args.smoke:
            smoke_protocol = {**protocol, "budgets": [20], "support_pools": [0]}
            smoke_rows = evaluate(dataset, smoke_protocol, source, args.output, deadline)
            write_rows(args.output / "smoke_validation_metrics.csv", smoke_rows)
    else:
        rows = evaluate(dataset, protocol, source, args.output, deadline)
        write_rows(args.output / "test_metrics.csv", rows)
    if before != source_hashes(original) or execution != code_hashes():
        raise ValueError("Execution code or historical source weights changed during stage")
    if args.stage == "test":
        verify_seal(seal, protocol, args.output, args.data, original)
    save_json(
        args.output / f"{args.stage}_provenance.json",
        {**metadata, "status": "completed", "elapsed_seconds": time.monotonic() - started},
    )
    print(f"Completed {args.stage}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
