"""Independent support collections, residual-head adaptation, and privileged diagnosis."""

import argparse
import csv
import importlib.metadata
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt
from .cli import provenance
from .data import collect, file_hash, load_dataset, transitions
from .evaluation import rollout_errors, support_batch
from .identification import PhysicsPredictor, coverage_distance, identify, pool_task, ridge_head
from .revalidation import code_hashes, collection_config, save_json, source_hashes
from .stability import episode_errors
from .training import load_models


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_ridge(rows):
    """Validation types receive equal weight regardless of their task counts."""
    if any(not r["split"].startswith("validation_") for r in rows):
        raise ValueError("Ridge selection accepts validation only")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["seed"], r["budget"], r["penalty"]][r["split"]].append(r["h10_nmse"])
    candidates = defaultdict(list)
    for (seed, budget, penalty), types in groups.items():
        score = float(np.mean([np.mean(v) for v in types.values()]))
        if not np.isfinite(score):
            score = float("inf")
        candidates[seed, budget].append((score, -penalty, penalty))
    result = {}
    for (seed, budget), values in candidates.items():
        score, _, penalty = min(values)
        if not np.isfinite(score):
            raise ValueError("Every ridge candidate is nonfinite")
        result[f"{seed}/{budget}"] = {"penalty": penalty, "validation_h10": score}
    return result


def audit_collection(seed, task_count):
    proposed = {seed + i * 10000 + j for i in range(task_count) for j in range(12)}
    audit = {}
    for path in Path("data").rglob("manifest.json"):
        meta = json.loads(path.read_text())
        if "collection_seed" not in meta:
            continue
        previous = {
            meta["collection_seed"] + i * 10000 + j
            for i, r in enumerate(meta["files"])
            for j in range(r["state_shape"][0])
        }
        if proposed & previous:
            raise ValueError(f"Support streams overlap existing data: {path}")
        audit[path.as_posix()] = file_hash(path)
    return audit


def model_metrics(model, parameters, task, probe):
    query = transitions(task, 4, 12)
    with torch.no_grad():
        one = functional_call(model, parameters, query[:2])
        matched = functional_call(model, parameters, probe[:2])
        result = {
            "query_delta_mse": float(((one - query[2]) / model.delta_std).square().mean()),
            "probe_nmse": float(((matched - probe[2]) / model.state_std).square().mean()),
            "h10_nmse": rollout_errors(model, parameters, task, 4, [10], 20, window_horizon=20)[10],
        }
    errors = episode_errors(model, parameters, task, 4, [10, 100])
    result["start_h10_nmse"] = float(np.mean(errors[10]))
    result["h100_nmse"] = float(np.mean(errors[100]))
    result.update({f"episode_h100_{i}": v for i, v in enumerate(errors[100])})
    return result


def physics_metrics(predictor, theta, task, probe, model):
    states, actions = task["states"][4:].numpy(), task["actions"][4:].numpy()
    std = model.state_std.numpy()
    query = transitions(task, 4, 12)
    one = predictor.predict(query[0].numpy(), query[1].numpy(), theta)
    matched = predictor.predict(probe[0].numpy(), probe[1].numpy(), theta)
    errors = predictor.rollout(states, actions, theta, [10, 100])
    starts = list(range(0, 81, 20))
    window_states = np.concatenate([states[:, start : start + 11] for start in starts])
    window_actions = np.concatenate([actions[:, start : start + 10] for start in starts])
    window = predictor.rollout(window_states, window_actions, theta, [10])[10]
    episodes = np.mean((errors[100] / std) ** 2, axis=-1)
    return {
        "query_delta_mse": float(
            np.mean(((one - query[2].numpy()) / model.delta_std.numpy()) ** 2)
        ),
        "probe_nmse": float(np.mean(((matched - probe[2].numpy()) / std) ** 2)),
        "h10_nmse": float(np.mean((window / std) ** 2)),
        "start_h10_nmse": float(np.mean((errors[10] / std) ** 2)),
        "h100_nmse": float(np.mean(episodes)),
        **{f"episode_h100_{i}": float(v) for i, v in enumerate(episodes)},
    }


def run(args):
    cfg = json.loads(args.config.read_text())
    source = json.loads(Path(cfg["source_config"]).read_text())
    tasks_cfg = json.loads(Path(cfg["task_protocol"]).read_text())
    if args.smoke:
        cfg["training_seeds"] = [0]
        cfg["support_pools"] = [0]
        cfg["budgets"] = [20]
        cfg["collection_seed"] += 10000000
        cfg["probe_count"] = 16
        cfg["ridge_penalties"] = [0.01, 0.1]
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = provenance(cfg, {}, torch.device("cpu"))
    meta["dependencies"]["scipy"] = importlib.metadata.version("scipy")
    if meta["git_dirty"] and not args.smoke:
        raise ValueError("Full diagnosis requires a clean source checkout")
    meta.update(
        smoke=args.smoke,
        checkpoint_hashes=source_hashes(Path(cfg["source_checkpoints"])),
        code_hashes=code_hashes(),
    )
    args.output.mkdir(parents=True)
    start = time.monotonic()

    def monitor(label):
        if time.monotonic() - start > cfg["timeout_seconds"]:
            raise TimeoutError("Diagnosis exceeded its predeclared time limit")
        print(f"{label} elapsed={time.monotonic() - start:.1f}s", flush=True)

    simulator = PhysicsPredictor()
    try:
        original, specifications = {}, {}
        for role in ("validation", "test"):
            data, manifest = load_dataset(
                Path(cfg["fixed_query_data"]) / role,
                collection_config(tasks_cfg, source, role),
                torch.device("cpu"),
            )
            meta[f"fixed_{role}_manifest"] = manifest
            for split, tasks in data.items():
                chosen = tasks[:1] if args.smoke else tasks
                if args.smoke and split not in (
                    "validation_single",
                    "validation_composition",
                    "test_single",
                ):
                    continue
                original[split] = chosen
                names = {x["id"] for x in chosen}
                specifications[split] = [
                    x for x in tasks_cfg[f"{role}_environments"][split] if x["id"] in names
                ]
        count = sum(map(len, specifications.values()))
        meta["historical_dataset_audit"] = audit_collection(cfg["collection_seed"], count)
        data_cfg = {
            "domain": source["domain"],
            "task": source["task"],
            "data": {**source["data"], "seed": cfg["collection_seed"]},
            "environments": specifications,
        }
        collect(data_cfg, args.data)
        manifest_path = args.data / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["diagnostic_episode_usage"] = (
            "All 12 episodes are support data: pools [0:4], [4:8], [8:12]. Generic coverage_query describes additional support pools; evaluation queries come exclusively from fixed_query_data."
        )
        save_json(manifest_path, manifest)
        fresh, meta["data_manifest"] = load_dataset(args.data, data_cfg, torch.device("cpu"))
        models = {
            seed: load_models(
                Path(cfg["source_checkpoints"]) / f"seed_{seed}", source, torch.device("cpu")
            )
            for seed in cfg["training_seeds"]
        }
        reference = models[cfg["training_seeds"][0]]["pretrained"]
        for bank in models.values():
            for model in bank.values():
                assert torch.equal(model.state_std, reference.state_std)
                assert torch.equal(model.delta_std, reference.delta_std)
        source_data, source_manifest = load_dataset(
            Path(cfg["source_data"]), source, torch.device("cpu")
        )
        meta["source_data_manifest"] = source_manifest
        batches = [transitions(t, 0, 12) for t in source_data["train"]]
        pool = tuple(torch.cat([b[i] for b in batches]) for i in range(3))
        indices = np.random.default_rng(cfg["probe_seed"]).choice(
            len(pool[0]), cfg["probe_count"], replace=False
        )
        probe_x, probe_u = pool[0][indices], pool[1][indices]
        np.savez_compressed(
            args.data / "matched_probes.npz",
            states=probe_x.numpy(),
            actions=probe_u.numpy(),
            source_indices=indices,
        )
        meta["matched_probes_sha256"] = file_hash(args.data / "matched_probes.npz")
        nominal = simulator.predict(probe_x.numpy(), probe_u.numpy(), [1.0, 0.05])
        scenarios = []
        probe_rows = []
        for split, original_tasks in original.items():
            for old, new, spec in zip(
                original_tasks, fresh[split], specifications[split], strict=True
            ):
                assert old["id"] == new["id"] == spec["id"]
                truth = np.array([spec["actuator_scale"], spec["damping_addition"]])
                target = simulator.predict(probe_x.numpy(), probe_u.numpy(), truth)
                probe_rows.append(
                    {
                        "split": split,
                        "environment": old["id"],
                        "gain": truth[0],
                        "damping": truth[1],
                        "matched_nominal_shift_nmse": float(
                            np.mean(((target - nominal) / reference.state_std.numpy()) ** 2)
                        ),
                    }
                )
                for support_pool in cfg["support_pools"]:
                    task = pool_task(new, old, support_pool)
                    ss = cfg["support_seed"] + len(scenarios) * 100
                    scenarios.append(
                        (
                            split,
                            spec,
                            support_pool,
                            task,
                            ss,
                            (probe_x, probe_u, torch.tensor(target, dtype=torch.float32)),
                        )
                    )
        write_rows(args.output / "matched_probes.csv", probe_rows)
        scores = []
        for seed, bank in models.items():
            for split, spec, support_pool, task, ss, _ in scenarios:
                if not split.startswith("validation_"):
                    continue
                for k in cfg["budgets"]:
                    batch = support_batch(task, 4, k, ss)
                    for penalty in cfg["ridge_penalties"]:
                        params = ridge_head(bank["pretrained"], batch, penalty)
                        score = rollout_errors(
                            bank["pretrained"], params, task, 4, [10], 20, window_horizon=20
                        )[10]
                        scores.append(
                            {
                                "seed": seed,
                                "split": split,
                                "environment": task["id"],
                                "pool": support_pool,
                                "budget": k,
                                "penalty": penalty,
                                "h10_nmse": score,
                            }
                        )
            monitor(f"Ridge validation seed={seed}")
        write_rows(args.output / "ridge_validation.csv", scores)
        settings = select_ridge(scores)
        save_json(
            args.output / "selection.json",
            {
                "selections": settings,
                "validation_sha256": file_hash(args.output / "ridge_validation.csv"),
                "checkpoint_hashes": meta["checkpoint_hashes"],
                "code_hashes": meta["code_hashes"],
                "development_only": True,
            },
        )
        learned, physical, coverage = [], [], []
        oracle_cache = {}
        for split, spec, support_pool, task, ss, probe in scenarios:
            if split.startswith("validation_"):
                continue
            identity = {"split": split, "environment": task["id"], "pool": support_pool}
            truth = np.array([spec["actuator_scale"], spec["damping_addition"]])
            if task["id"] not in oracle_cache:
                oracle_cache[task["id"]] = physics_metrics(simulator, truth, task, probe, reference)
            for k in cfg["budgets"]:
                batch = support_batch(task, 4, k, ss)
                coverage.append(
                    {
                        **identity,
                        "budget": k,
                        "support_seed": ss,
                        **coverage_distance(reference, batch, transitions(task, 4, 12)),
                    }
                )
                t0 = time.perf_counter()
                theta, diag = identify(
                    simulator,
                    tuple(b.numpy() for b in batch),
                    reference.delta_std.numpy(),
                    cfg["identification_max_evaluations"],
                )
                fit_seconds = time.perf_counter() - t0
                physics_row = physics_metrics(simulator, theta, task, probe, reference)
                physical.append(
                    {
                        **identity,
                        "budget": k,
                        "estimated_gain": float(theta[0]),
                        "estimated_damping": float(theta[1]),
                        "true_gain": truth[0],
                        "true_damping": truth[1],
                        "fit_seconds": fit_seconds,
                        **diag,
                        **physics_row,
                        **{
                            f"oracle_{key}": value
                            for key, value in oracle_cache[task["id"]].items()
                        },
                    }
                )
                for seed, bank in models.items():
                    for method in (
                        "maml",
                        "finetune",
                        "ridge_head",
                        "maml_frozen",
                        "pooled_frozen",
                    ):
                        model = bank["maml"] if method.startswith("maml") else bank["pretrained"]
                        t0 = time.perf_counter()
                        penalty = 0.0
                        if method.endswith("frozen"):
                            params = OrderedDict(model.named_parameters())
                        elif method == "ridge_head":
                            penalty = settings[f"{seed}/{k}"]["penalty"]
                            params = ridge_head(model, batch, penalty)
                        else:
                            params = adapt(model, batch, **cfg["adaptation"])
                        elapsed = time.perf_counter() - t0
                        learned.append(
                            {
                                **identity,
                                "budget": k,
                                "seed": seed,
                                "method": method,
                                "ridge_penalty": penalty,
                                "adapt_seconds": elapsed,
                                **model_metrics(model, params, task, probe),
                            }
                        )
            write_rows(args.output / "learned_metrics.csv", learned)
            write_rows(args.output / "physical_metrics.csv", physical)
            write_rows(args.output / "coverage.csv", coverage)
            monitor(f"Evaluated {split}/{task['id']} pool={support_pool}")
        assert source_hashes(Path(cfg["source_checkpoints"])) == meta["checkpoint_hashes"]
        assert code_hashes() == meta["code_hashes"]
        meta.update(
            status="completed",
            elapsed_seconds=time.monotonic() - start,
            output_hashes={p.name: file_hash(p) for p in args.output.iterdir() if p.is_file()},
        )
    except BaseException as error:
        meta.update(status="failed", error=repr(error), elapsed_seconds=time.monotonic() - start)
        raise
    finally:
        simulator.close()
        save_json(args.output / "provenance.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cartpole_identification.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
