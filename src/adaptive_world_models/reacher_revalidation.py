"""Frozen Reacher checkpoints: sealed validation selection and independent test."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt
from .cli import provenance
from .data import file_hash, fit_normalization
from .evaluation import support_batch
from .reacher_pilot import collect_tasks, prediction_errors
from .replication import pinned_json, write_csv
from .revalidation import code_hashes, save_json
from .training import load_models, state_hash

METRICS = (
    "teacher_nmse",
    "h1_nmse",
    "h10_nmse",
    "h50_nmse",
    "h100_nmse",
    "rollout_auc",
    "h100_p95",
    "h100_max",
)


def grouped(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def tree_hashes(root):
    return {
        p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def write_gzip(path, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def read_gzip(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def checkpoint_lock(protocol):
    """Bind every source artifact to the already published pilot result."""
    commit = protocol["reference_commit"]
    pilot = pinned_json(commit, "results/reacher_pilot_v1/provenance.json")
    assert pilot["status"] == "completed" and not pilot["git_dirty"] and not pilot["smoke"]
    assert pilot["config"] == pinned_json(commit, "configs/reacher_pilot.json")
    archive = pinned_json(commit, "results/reacher_pilot_v1/archive_hashes.json")
    for name, digest in archive.items():
        assert file_hash(Path("results/reacher_pilot_v1") / name) == digest
    for root, hashes in (
        (Path(protocol["checkpoints"]), pilot["output_hashes"]),
        (Path("data/reacher_pilot_v1"), pilot["data_hashes"]),
    ):
        for name, digest in hashes.items():
            assert file_hash(root / name) == digest, str(root / name)
    current = code_hashes()
    assert all(current[name] == digest for name, digest in pilot["code_hashes"].items())
    source = []
    for item in pilot["manifests"][0]["files"]:
        with np.load(
            Path("data/reacher_pilot_v1/source") / item["path"], allow_pickle=False
        ) as data:
            source.append({k: torch.from_numpy(data[k]) for k in ("states", "actions")})
    normalization = fit_normalization(source)
    for seed in protocol["seeds"]:
        for method in ("maml", "pretrained"):
            ckpt = torch.load(
                Path(protocol["checkpoints"]) / f"seed_{seed}/{method}.pt", weights_only=True
            )
            assert all(
                torch.equal(value, ckpt["state_dict"][key]) for key, value in normalization.items()
            )
    return {
        "reference_commit": commit,
        "output_hashes": pilot["output_hashes"],
        "data_hashes": pilot["data_hashes"],
        "source_normalization_verified": True,
    }


def candidates(protocol):
    return [{"candidate": "zero", "learning_rate": 0.0, "steps": 0}] + [
        {"candidate": f"lr{lr:g}_s{steps}", "learning_rate": lr, "steps": steps}
        for lr in protocol["learning_rates"]
        for steps in protocol["update_steps"]
    ]


def task_pairs(tasks):
    return {(t["shoulder_scale"], t["wrist_scale"]) for t in tasks}


def validate_protocol(protocol):
    assert protocol["seeds"] == [0, 1, 2] and protocol["budgets"] == [20, 100]
    assert protocol["learning_rates"] == [0.001, 0.01, 0.05, 0.1]
    assert protocol["update_steps"] == [1, 5, 10, 20]
    assert protocol["group_harm_guard"] == 1.1
    assert protocol["data"] == {
        "episodes_per_environment": 12,
        "support_episodes": 4,
        "steps": 100,
        "action_hold": 5,
        "reset_mode": "official",
    }
    tasks = protocol["validation_tasks"] + protocol["test_tasks"]
    assert len(task_pairs(tasks)) == len(tasks) == 36
    assert len({t["id"] for t in tasks}) == len(tasks)
    for role, count in (("validation", 4), ("test", 8)):
        assert len(protocol[f"{role}_collection_seeds"]) == 3
        assert all(len(v) == count for v in grouped(protocol[f"{role}_tasks"], ("group",)).values())
    for task in tasks:
        a, b = task["shoulder_scale"], task["wrist_scale"]
        assert min(a, b) > 0 and np.isfinite([a, b]).all()
        if task["group"] == "single":
            assert (a == 1) != (b == 1) and 0.6 <= min(a, b) <= max(a, b) <= 1.4
        elif task["group"] == "composition":
            assert a != 1 and b != 1 and 0.6 <= min(a, b) <= max(a, b) <= 1.4
        else:
            assert task["group"] == "ood" and (min(a, b) < 0.6 or max(a, b) > 1.4)


def audit_new_pairs(tasks):
    proposed = task_pairs(tasks)
    for path in Path("data").rglob("manifest_reacher.json"):
        previous = json.loads(path.read_text())
        if proposed & task_pairs(previous["files"]):
            raise ValueError(f"Physical task reused from {path}")


def summarize(rows):
    """Pool episodes only within group/seed/collection; average collections before seeds."""
    fields = ("seed", "collection", "group", "budget", "method", "candidate")
    cells = []
    for key, items in grouped(rows, fields).items():
        endpoint = [float(r[f"episode_h100_{e}"]) for r in items for e in range(8)]
        cells.append(
            {
                **dict(zip(fields, key, strict=True)),
                **{m: float(np.mean([float(r[m]) for r in items])) for m in METRICS[:6]},
                "h100_p95": float(np.quantile(endpoint, 0.95)),
                "h100_max": float(np.max(endpoint)),
            }
        )
    seed_fields = ("seed", "group", "budget", "method", "candidate")
    seeds = [
        {
            **dict(zip(seed_fields, key, strict=True)),
            **{m: float(np.mean([r[m] for r in items])) for m in METRICS},
        }
        for key, items in grouped(cells, seed_fields).items()
    ]
    final_fields = ("group", "budget", "method", "candidate")
    summary = [
        {
            **dict(zip(final_fields, key, strict=True)),
            "metric": m,
            "mean": float(np.mean([r[m] for r in items])),
            "sd": float(np.std([r[m] for r in items], ddof=1)) if len(items) > 1 else 0.0,
            **{f"seed_{r['seed']}": r[m] for r in items},
        }
        for key, items in grouped(seeds, final_fields).items()
        for m in METRICS
    ]
    return cells, seeds, summary


def choose(cells, protocol):
    """Equal-weight paired mean/p95 ratios; shared setting per method and K."""
    baseline = {
        (str(r["seed"]), str(r["collection"]), r["group"], str(r["budget"]), r["method"]): r
        for r in cells
        if r["candidate"] == "zero"
    }
    scores, choices = [], {}
    for (method, budget, candidate), items in grouped(
        cells, ("method", "budget", "candidate")
    ).items():
        ratios = []
        for row in items:
            zero = baseline[
                str(row["seed"]), str(row["collection"]), row["group"], str(budget), method
            ]
            ratios.append(
                {
                    "group": row["group"],
                    **{
                        metric: float(row[metric]) / max(float(zero[metric]), 1e-12)
                        for metric in ("h100_nmse", "h100_p95")
                    },
                }
            )
        guard = max(
            float(np.mean([r[m] for r in group]))
            for group in grouped(ratios, ("group",)).values()
            for m in ("h100_nmse", "h100_p95")
        )
        scores.append(
            {
                "method": method,
                "budget": int(budget),
                "candidate": candidate,
                "score": float(np.mean([0.5 * (r["h100_nmse"] + r["h100_p95"]) for r in ratios])),
                "worst_group_ratio": guard,
                "eligible": guard <= protocol["group_harm_guard"],
            }
        )
    lookup = {r["candidate"]: r for r in candidates(protocol)}
    for (method, budget), rows in grouped(scores, ("method", "budget")).items():
        winner = min(
            (r for r in rows if r["eligible"]),
            key=lambda r: (
                r["score"],
                lookup[r["candidate"]]["steps"],
                lookup[r["candidate"]]["learning_rate"],
            ),
        )
        choices[f"{method}_k{budget}"] = dict(lookup[winner["candidate"]])
    return choices, scores


def parameter_path(model, batch, settings):
    """Reuse SGD prefixes without changing a candidate's numerical trajectory."""
    result = {"zero": OrderedDict(model.named_parameters())}
    by_lr = grouped([s for s in settings if s["steps"]], ("learning_rate",))
    for (lr,), items in by_lr.items():
        parameters, previous = None, 0
        for item in sorted(items, key=lambda s: s["steps"]):
            parameters = adapt(model, batch, lr, item["steps"] - previous, parameters=parameters)
            result[item["candidate"]] = parameters
            previous = item["steps"]
    return result


def verify_selection(protocol, archive):
    seal = json.loads((archive / "selection_seal.json").read_text())
    assert seal == pinned_json("HEAD", (archive / "selection_seal.json").as_posix())
    assert seal["protocol"] == protocol and seal["code_hashes"] == code_hashes()
    assert seal["checkpoint_lock"] == checkpoint_lock(protocol)
    for name, digest in seal["archive_hashes"].items():
        assert file_hash(archive / name) == digest
    meta = json.loads((archive / "provenance.json").read_text())
    for path, digest in meta["data_hashes"].items():
        assert file_hash(Path(path)) == digest
    rows = read_gzip(archive / "metrics.csv.gz")
    cells, _, _ = summarize(rows)
    recomputed, _ = choose(cells, protocol)
    assert recomputed == seal["choices"]
    return seal


def run(protocol, role, output, data_root, archive, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    validate_protocol(protocol)
    meta = provenance(protocol, {}, torch.device("cpu"))
    if not smoke and meta["git_dirty"]:
        raise ValueError("Full evaluation requires clean committed source")
    source_lock, execution = checkpoint_lock(protocol), code_hashes()
    selection = (
        verify_selection(protocol, Path(protocol["validation_archive"])) if role == "test" else None
    )
    pilot = pinned_json(protocol["reference_commit"], "configs/reacher_pilot.json")
    tasks = pilot["validation_tasks"][::2] if smoke else protocol[f"{role}_tasks"]
    if not smoke:
        audit_new_pairs(tasks)
    for directory in (output, data_root, archive):
        if directory.exists():
            raise FileExistsError(directory)
    output.mkdir(parents=True)
    archive.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    meta.update(
        role=role,
        smoke=smoke,
        checkpoint_lock=source_lock,
        code_hashes=execution,
        selection_seal=selection,
        interpretation="Independent fixed-checkpoint Reacher test"
        if role == "test"
        else "Adaptation selection only; validation evidence",
    )
    save_json(output / "provenance.json", {**meta, "status": "running"})
    datasets, manifests = [], []
    collection_seeds = [770100101] if smoke else protocol[f"{role}_collection_seeds"]
    for collection, seed in enumerate(collection_seeds):
        dataset, manifest = collect_tasks(
            tasks, protocol["data"], seed, data_root / f"collection_{collection}", deadline
        )
        datasets.append(dataset)
        manifests.append(manifest)
    data_hashes = {
        str(data_root / k).replace("\\", "/"): v for k, v in tree_hashes(data_root).items()
    }
    all_rows, supports, curve_cells = [], [], defaultdict(list)
    for seed in [0] if smoke else protocol["seeds"]:
        models = load_models(
            Path(protocol["checkpoints"]) / f"seed_{seed}", pilot, torch.device("cpu")
        )
        before = {m: state_hash(model.state_dict()) for m, model in models.items()}
        rows, traces = [], []
        for collection, dataset in enumerate(datasets):
            for index, task in enumerate(dataset):
                for budget in protocol["budgets"]:
                    sample_seed = (
                        (930100101 if smoke else protocol[f"{role}_support_seed"])
                        + collection * 1000000
                        + index * 1000
                    )
                    batch = support_batch(task, 4, budget, sample_seed)
                    if budget == 100:
                        small = support_batch(task, 4, 20, sample_seed)
                        assert all(
                            torch.equal(s, b[:20]) for s, b in zip(small, batch, strict=True)
                        )
                    supports.append(
                        {
                            "seed": seed,
                            "collection": collection,
                            "environment": task["id"],
                            "budget": budget,
                            "sample_seed": sample_seed,
                            "sha256": hashlib.sha256(
                                b"".join(x.numpy().tobytes() for x in batch)
                            ).hexdigest(),
                        }
                    )
                    for method in ("maml", "finetune"):
                        model = models["maml" if method == "maml" else "pretrained"]
                        settings = candidates(protocol)
                        if role == "test":
                            chosen = selection["choices"][f"{method}_k{budget}"]
                            selected = {
                                r["candidate"]: r for r in (settings[0], settings[-1], chosen)
                            }
                            settings = list(selected.values())
                        parameters = parameter_path(model, batch, settings)
                        outcomes = {}
                        for setting in settings:
                            if time.monotonic() > deadline:
                                raise TimeoutError(
                                    "Reacher revalidation deadline exceeded; preserve partial run"
                                )
                            candidate = setting["candidate"]
                            values = prediction_errors(
                                model,
                                parameters[candidate],
                                task["states"][4:],
                                task["actions"][4:],
                            )
                            if not np.isfinite(values).all():
                                save_json(
                                    output / "failure.json",
                                    {
                                        "seed": seed,
                                        "task": task["id"],
                                        "method": method,
                                        "budget": budget,
                                        "setting": setting,
                                    },
                                )
                                raise FloatingPointError(
                                    "Nonfinite candidate; preserve failure without selective exclusion"
                                )
                            outcomes[candidate] = values
                        reported = (
                            [(s["candidate"], s["candidate"]) for s in settings]
                            if role == "validation"
                            else [
                                ("frozen", "zero"),
                                ("legacy", "lr0.1_s20"),
                                ("selected", chosen["candidate"]),
                            ]
                        )
                        for label, candidate in reported:
                            values = outcomes[candidate]
                            identity = {
                                "seed": seed,
                                "collection": collection,
                                "environment": task["id"],
                                "group": tasks[index]["group"],
                                "budget": budget,
                                "method": method,
                                "candidate": label,
                            }
                            rows.append(
                                {
                                    **identity,
                                    "teacher_nmse": float(values[..., 1].mean()),
                                    "rollout_auc": float(values[..., 0].mean()),
                                    **{
                                        f"h{h}_nmse": float(values[:, h - 1, 0].mean())
                                        for h in (1, 10, 50, 100)
                                    },
                                    **{
                                        f"episode_h100_{e}": float(values[e, -1, 0])
                                        for e in range(8)
                                    },
                                }
                            )
                            traces.append(values)
                            if role == "test":
                                key = (
                                    seed,
                                    collection,
                                    tasks[index]["group"],
                                    budget,
                                    method,
                                    label,
                                )
                                curve_cells[key].append(values.mean(0))
            print(f"Completed {role} seed {seed}, collection {collection}", flush=True)
        assert before == {m: state_hash(model.state_dict()) for m, model in models.items()}
        values = np.stack(traces)
        np.savez_compressed(output / f"seed_{seed}_traces.npz", terms=values)
        # Independently verify all serialized endpoints and one-step/recursive alignment.
        assert np.array_equal(values[:, :, 0, 0], values[:, :, 0, 1])
        for index, row in enumerate(rows):
            assert row["h100_nmse"] == float(values[index, :, -1, 0].mean())
            assert row["teacher_nmse"] == float(values[index, ..., 1].mean())
            assert all(row[f"episode_h100_{e}"] == float(values[index, e, -1, 0]) for e in range(8))
        all_rows.extend(rows)
    for items in grouped(supports, ("collection", "environment", "budget")).values():
        assert len({r["sha256"] for r in items}) == 1
    for items in grouped(
        [r for r in all_rows if r["candidate"] in ("zero", "frozen")],
        ("seed", "collection", "environment", "method"),
    ).values():
        assert len(items) == 2 and all(items[0][m] == items[1][m] for m in METRICS[:6])
    cells, seed_rows, summary = summarize(all_rows)
    write_gzip(archive / "metrics.csv.gz", all_rows)
    for name, rows in (
        ("support_samples", supports),
        ("seed_collection_summary", cells),
        ("seed_summary", seed_rows),
        ("summary", summary),
    ):
        write_csv(archive / f"{name}.csv", rows)
    if curve_cells:
        curves = []
        for key, values in curve_cells.items():
            identity = dict(
                zip(
                    ("seed", "collection", "group", "budget", "method", "candidate"),
                    key,
                    strict=True,
                )
            )
            curve = np.mean(values, axis=0)
            for step in range(100):
                curves.append(
                    {
                        **identity,
                        "step": step + 1,
                        "recursive_nmse": float(curve[step, 0]),
                        "teacher_nmse": float(curve[step, 1]),
                    }
                )
        write_gzip(archive / "group_curves.csv.gz", curves)
    assert source_lock == checkpoint_lock(protocol) and execution == code_hashes()
    assert all(file_hash(Path(path)) == digest for path, digest in data_hashes.items())
    meta.update(
        status="completed",
        manifests=manifests,
        data_hashes=data_hashes,
        elapsed_seconds=time.monotonic() - started,
        records=len(all_rows),
        output_hashes={k: v for k, v in tree_hashes(output).items() if k != "provenance.json"},
    )
    save_json(output / "provenance.json", meta)
    save_json(archive / "provenance.json", meta)
    save_json(archive / "protocol.json", protocol)
    save_json(
        archive / "integrity.json",
        {
            "records": len(all_rows),
            "nonfinite_entries": 0,
            "source_checkpoints_unchanged": True,
            "source_only_normalization_verified": True,
            "nested_support_verified": True,
            "same_support_across_methods_and_seeds": True,
            "frozen_invariance_across_budgets": True,
            "episode_streams_disjoint": True,
            "validation_test_physical_tasks_disjoint": not smoke,
            "full_episode_traces_verified": True,
        },
    )
    if role == "validation":
        choices, scores = choose(cells, protocol)
        write_csv(archive / "candidate_scores.csv", scores)
        save_json(
            archive / "selection_seal.json",
            {
                "choices": choices,
                "protocol": protocol,
                "code_hashes": execution,
                "checkpoint_lock": source_lock,
                "archive_hashes": tree_hashes(archive),
                "source_commit": meta["git_commit"],
            },
        )
        print(json.dumps(choices), flush=True)
    print(
        json.dumps(
            {"role": role, "records": len(all_rows), "elapsed_seconds": meta["elapsed_seconds"]}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/reacher_revalidation.json"))
    parser.add_argument("--role", choices=("validation", "test"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    suffix = "smoke" if args.smoke else args.role
    run(
        protocol,
        args.role,
        Path(f"outputs/reacher_revalidation_v1/{suffix}"),
        Path(f"data/reacher_revalidation_v1/{suffix}"),
        Path("outputs/reacher_revalidation_v1/smoke_archive")
        if args.smoke
        else Path(f"results/reacher_revalidation_v1/{suffix}"),
        args.smoke,
    )


if __name__ == "__main__":
    main()
