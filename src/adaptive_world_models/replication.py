"""Frozen-model collection replication and teacher-forced/open-loop decomposition."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt, prediction_loss
from .boundary import matched_training_audit, verify_historical
from .cli import provenance
from .config import config_hash, load_config
from .data import collect, file_hash, load_dataset
from .diversity import historical_audit
from .diversity_run import checkpoint_hashes
from .evaluation import support_batch
from .revalidation import code_hashes, save_json
from .training import load_models, state_hash

TERMS = ("rollout", "teacher_forced", "propagated_input", "cross_term", "circle_defect")
METHODS = ("maml", "finetune", "maml_frozen", "pooled_frozen")
COMPONENTS = ("cart_position", "pole_cos", "pole_sin", "cart_velocity", "pole_velocity")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pinned_json(commit, path):
    raw = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    return json.loads(raw)


def checkpoint_lock(protocol):
    """Verify committed historical seals without changing their execution contracts."""
    boundary = json.loads(Path(protocol["boundary_protocol"]).read_text())
    assert boundary == pinned_json(protocol["reference_commit"], protocol["boundary_protocol"])
    previous = verify_historical(boundary)
    root = Path(protocol["boundary_run"])
    seal = json.loads((root / "selection_seal.json").read_text())
    assert seal == pinned_json(
        protocol["reference_commit"], "results/cartpole_boundary_selection_v1/selection_seal.json"
    )
    assert seal["checkpoint_hashes"] == checkpoint_hashes(root)
    assert seal["historical"] == previous
    assert seal["validation_metrics_sha256"] == file_hash(root / "validation_metrics.csv")
    current = code_hashes()
    for name, digest in seal["code_hashes"].items():
        assert current[name] == digest, name
    for directory in ("results/cartpole_boundary_selection_v1", "results/cartpole_boundary_v1"):
        hashes = pinned_json(protocol["reference_commit"], directory + "/archive_hashes.json")
        for name, digest in hashes.items():
            assert file_hash(Path(directory) / name) == digest, name
    matched_training_audit(root, boundary)
    return {
        "tasks9_tasks25": previous["checkpoint_hashes"],
        "tasks17": checkpoint_hashes(root),
        "boundary_protocol_hash": config_hash(boundary),
        "boundary_selection_sha256": file_hash(root / "selection_seal.json"),
    }


def collection_config(protocol, batch, smoke=False):
    boundary = json.loads(Path(protocol["boundary_protocol"]).read_text())
    original = load_config(boundary["reference_config"])
    targets = boundary["test_environments"]
    if smoke:
        targets = {split: tasks[:1] for split, tasks in targets.items()}
    return {
        "domain": original["domain"],
        "task": original["task"],
        "data": {
            **original["data"],
            "episodes_per_environment": 12,
            "support_episodes": 4,
            "seed": (
                protocol["smoke_collection_seed"] + batch * 1000000
                if smoke
                else protocol["collection_seeds"][batch]
            ),
        },
        "environments": targets,
    }


def streams(config):
    return {
        config["data"]["seed"] + i * 10000 + j
        for i in range(sum(map(len, config["environments"].values())))
        for j in range(12)
    }


def verify_dataset_identity(directory, config):
    dataset, manifest = load_dataset(directory, config, torch.device("cpu"))
    seeds = []
    for index, record in enumerate(manifest["files"]):
        expected = [config["data"]["seed"] + index * 10000 + i for i in range(12)]
        with np.load(directory / record["path"], allow_pickle=False) as arrays:
            assert arrays["episode_seeds"].tolist() == expected
        seeds.extend(expected)
    assert len(set(seeds)) == len(seeds)
    return dataset, manifest


@torch.no_grad()
def prediction_trace(model, parameters, query_states, query_actions):
    """e_t = l_t + p_t; squared error adds a signed interaction term.

    Only the teacher-forced diagnostic uses intermediate observations. The
    recursive branch receives the initial state and recorded future actions.
    No projection, correction, or refitting is applied to either prediction.
    """
    steps, dimensions = query_actions.shape[1], query_states.shape[-1]
    recursive, values, teacher_values = query_states[:, 0].clone(), [], []
    for step in range(steps):
        teacher_values.append(
            functional_call(model, parameters, (query_states[:, step], query_actions[:, step]))
        )
        recursive = functional_call(model, parameters, (recursive, query_actions[:, step]))
        values.append(recursive)
    teachers = torch.stack(teacher_values, dim=1)
    predictions = torch.stack(values, dim=1)
    target = query_states[:, 1:]
    error = (predictions - target) / model.state_std
    local = (teachers - target) / model.state_std
    propagated = (predictions - teachers) / model.state_std
    circle = (
        (predictions[..., 1].square() + predictions[..., 2].square() - 1).abs()
        if dimensions >= 3
        else torch.zeros_like(error[..., 0])
    )
    terms = torch.stack(
        (
            error.square().mean(-1),
            local.square().mean(-1),
            propagated.square().mean(-1),
            2 * (local * propagated).mean(-1),
            circle,
        ),
        dim=-1,
    )
    finite = torch.isfinite(terms).all(-1)
    residual = (terms[..., 0] - terms[..., 1:4].sum(-1)).abs()
    scale = terms[..., :4].abs().sum(-1).clamp_min(1)
    relative_gap = float((residual[finite] / scale[finite]).max()) if finite.any() else 0.0
    if relative_gap > 2e-6:
        raise AssertionError("Prediction error decomposition failed")
    assert torch.equal(terms[:, 0, 0], terms[:, 0, 1])
    assert torch.count_nonzero(terms[:, 0, 2:4]) == 0
    return {
        "terms": terms.cpu().numpy(),
        "components": torch.stack((error.square(), local.square()), dim=-1).mean(0).cpu().numpy(),
        "teacher_delta_mse": float(((teachers - target) / model.delta_std).square().mean()),
        "identity_relative_gap": relative_gap,
    }


def trace_summary(trace):
    values = trace["terms"]
    total, local = values[..., 0], values[..., 1]
    result = {
        "teacher_state_nmse": float(local.mean()),
        "teacher_delta_mse": trace["teacher_delta_mse"],
        "rollout_auc": float(total.mean()),
        "h100_nmse": float(total[:, -1].mean()),
        "h100_p95": float(np.quantile(total[:, -1], 0.95)),
        "h100_max": float(total[:, -1].max()),
        "h100_exceedance_fraction": float(np.mean(total[:, -1] > 1)),
        "nonfinite_entries": int(np.count_nonzero(~np.isfinite(values))),
        "identity_relative_gap": trace["identity_relative_gap"],
    }
    for horizon in (1, 5, 10, 20, 50, 100):
        result[f"h{horizon}_nmse"] = float(total[:, horizon - 1].mean())
    for episode in range(len(values)):
        result[f"episode_h100_{episode}"] = float(total[episode, -1])
        result[f"episode_teacher_{episode}"] = float(local[episode].mean())
        result[f"episode_auc_{episode}"] = float(total[episode].mean())
    for i, name in enumerate(TERMS):
        result[f"end_{name}"] = float(values[:, -1, i].mean())
    for i, name in enumerate(COMPONENTS[: trace["components"].shape[1]]):
        result[f"end_rollout_{name}"] = float(trace["components"][-1, i, 0])
        result[f"mean_teacher_{name}"] = float(trace["components"][:, i, 1].mean())
    return result


def run_evaluation(datasets, protocol, output, deadline, smoke=False):
    boundary = json.loads(Path(protocol["boundary_protocol"]).read_text())
    original = load_config(boundary["reference_config"])
    seeds = [0] if smoke else protocol["training_seeds"]
    conditions = ["tasks9"] if smoke else protocol["conditions"]
    budgets = protocol["budgets"]
    indexed = [[(split, task) for split, tasks in d.items() for task in tasks] for d in datasets]
    support_audit, curve_rows = {}, []
    total_rows, frozen_checks, maximum_gap = 0, 0, 0.0
    for condition in conditions:
        root = Path(
            protocol["boundary_run"] if condition == "tasks17" else boundary["retained_run"]
        )
        for seed in seeds:
            models = load_models(root / condition / f"seed_{seed}", original, torch.device("cpu"))
            model_hashes = {name: state_hash(model.state_dict()) for name, model in models.items()}
            records, traces, grouped_curves = [], [], {}
            for task_index, (split, first) in enumerate(indexed[0]):
                tasks = [items[task_index][1] for items in indexed]
                assert all(t["id"] == first["id"] for t in tasks)
                frozen = {}
                for support_collection, task in enumerate(tasks):
                    for budget in budgets:
                        sample_seed = (
                            protocol["support_seed"]
                            + support_collection * 1000000
                            + task_index * 1000
                        )
                        batch = support_batch(task, 4, budget, sample_seed)
                        digest = hashlib.sha256(
                            b"".join(t.numpy().tobytes() for t in batch)
                        ).hexdigest()
                        identity = (first["id"], support_collection, budget)
                        if identity in support_audit:
                            assert support_audit[identity]["sha256"] == digest
                        else:
                            support_audit[identity] = {
                                "environment": first["id"],
                                "split": split,
                                "support_collection": support_collection,
                                "budget": budget,
                                "sample_seed": sample_seed,
                                "sha256": digest,
                            }
                        for method in METHODS:
                            if time.monotonic() > deadline:
                                raise TimeoutError("Collection replication exceeded stage budget")
                            model = models["maml" if method.startswith("maml") else "pretrained"]
                            parameters = (
                                adapt(model, batch, **protocol["adaptation"])
                                if method in ("maml", "finetune")
                                else OrderedDict(model.named_parameters())
                            )
                            support_loss = float(prediction_loss(model, parameters, batch).detach())
                            for query_collection, query in enumerate(tasks):
                                cache_key = (method, query_collection)
                                if method.endswith("_frozen") and cache_key in frozen:
                                    trace = frozen[cache_key]
                                    frozen_checks += 1
                                else:
                                    trace = prediction_trace(
                                        model, parameters, query["states"][4:], query["actions"][4:]
                                    )
                                    if method.endswith("_frozen"):
                                        frozen[cache_key] = trace
                                base = {
                                    "condition": condition,
                                    "seed": seed,
                                    "split": split,
                                    "environment": first["id"],
                                    "support_collection": support_collection,
                                    "query_collection": query_collection,
                                    "paired_collection": int(
                                        support_collection == query_collection
                                    ),
                                    "budget": budget,
                                    "method": method,
                                }
                                records.append(
                                    {
                                        **base,
                                        "support_delta_mse": support_loss,
                                        **trace_summary(trace),
                                    }
                                )
                                traces.append(trace["terms"])
                                maximum_gap = max(maximum_gap, trace["identity_relative_gap"])
                                if support_collection == query_collection:
                                    key = (split, support_collection, budget, method)
                                    bundle = np.concatenate(
                                        (
                                            trace["terms"].mean(0),
                                            trace["components"].reshape(100, -1),
                                        ),
                                        axis=-1,
                                    ).astype(np.float64)
                                    if key not in grouped_curves:
                                        grouped_curves[key] = [bundle, 1]
                                    else:
                                        grouped_curves[key][0] += bundle
                                        grouped_curves[key][1] += 1
                if (task_index + 1) % 8 == 0 or task_index + 1 == len(indexed[0]):
                    print(
                        f"Evaluated {condition} seed={seed} tasks={task_index + 1}/{len(indexed[0])}",
                        flush=True,
                    )
            assert model_hashes == {
                name: state_hash(model.state_dict()) for name, model in models.items()
            }
            stem = f"{condition}_seed_{seed}"
            write_csv(output / f"{stem}_metrics.csv", records)
            np.savez_compressed(output / f"{stem}_traces.npz", terms=np.stack(traces))
            total_rows += len(records)
            for (split, collection, budget, method), (sums, count) in grouped_curves.items():
                means = sums / count
                names = (
                    *TERMS,
                    *(f"{name}_{mode}" for name in COMPONENTS for mode in ("rollout", "teacher")),
                )
                for step, vector in enumerate(means, 1):
                    curve_rows.append(
                        {
                            "condition": condition,
                            "seed": seed,
                            "split": split,
                            "collection": collection,
                            "budget": budget,
                            "method": method,
                            "step": step,
                            **dict(zip(names, map(float, vector), strict=True)),
                        }
                    )
    for condition in conditions:
        write_csv(
            output / f"{condition}_curves.csv",
            [r for r in curve_rows if r["condition"] == condition],
        )
    write_csv(output / "support_samples.csv", list(support_audit.values()))
    return {
        "metric_rows": total_rows,
        "curve_rows": len(curve_rows),
        "support_sets": len(support_audit),
        "frozen_cache_reuses": frozen_checks,
        "maximum_identity_relative_gap": maximum_gap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_replication.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    assert protocol["conditions"] == ["tasks9", "tasks17", "tasks25"]
    assert protocol["training_seeds"] == [0, 1, 2] and protocol["budgets"] == [20, 100]
    assert protocol["adaptation"] == {"learning_rate": 0.1, "steps": 20}
    assert len(set(protocol["collection_seeds"])) == 3
    before = checkpoint_lock(protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = provenance(protocol, {}, torch.device("cpu"))
    if meta["git_dirty"] and not args.smoke:
        raise ValueError("Full replication requires clean committed source")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.data.exists():
        raise FileExistsError(args.data)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    execution = code_hashes()
    configs = [collection_config(protocol, i, args.smoke) for i in range(2 if args.smoke else 3)]
    new_streams = set()
    for config in configs:
        assert not new_streams & streams(config)
        new_streams |= streams(config)
    history = historical_audit(new_streams)
    meta.update(
        smoke=args.smoke,
        checkpoint_lock=before,
        code_hashes=execution,
        historical_data=history,
        interpretation="Fresh trajectory replication on previously studied physical task configurations.",
    )
    save_json(args.output / "provenance.json", {**meta, "status": "running"})
    datasets, manifests = [], []
    for i, config in enumerate(configs):
        if time.monotonic() > deadline:
            raise TimeoutError("Collection deadline exceeded")
        collect(config, args.data / f"collection_{i}")
        data, manifest = verify_dataset_identity(args.data / f"collection_{i}", config)
        datasets.append(data)
        manifests.append(manifest)
    data_hashes = {
        p.relative_to(args.data).as_posix(): file_hash(p)
        for p in sorted(args.data.rglob("*"))
        if p.is_file()
    }
    collection_seconds = time.monotonic() - started
    diagnostics = run_evaluation(datasets, protocol, args.output, deadline, args.smoke)
    assert before == checkpoint_lock(protocol) and execution == code_hashes()
    assert data_hashes == {
        p.relative_to(args.data).as_posix(): file_hash(p)
        for p in sorted(args.data.rglob("*"))
        if p.is_file()
    }
    save_json(
        args.output / "provenance.json",
        {
            **meta,
            "status": "completed",
            "collection_seconds": collection_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "data_hashes": data_hashes,
            "manifests": manifests,
            "diagnostics": diagnostics,
            "trace_terms": list(TERMS),
            "output_hashes": {
                p.name: file_hash(p)
                for p in sorted(args.output.iterdir())
                if p.name != "provenance.json"
            },
        },
    )
    print(json.dumps(diagnostics), flush=True)


if __name__ == "__main__":
    main()
