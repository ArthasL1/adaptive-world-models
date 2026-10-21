"""Archive sealed selection and audit fixed-data diversity results."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.config import config_hash
from adaptive_world_models.data import file_hash
from adaptive_world_models.diversity import source_layout, task_schedule
from adaptive_world_models.diversity_run import verify_seal

SPLITS = ("test_single", "test_composition", "test_ood")
TITLES = ("Single-factor shifts", "Unseen combinations", "Out-of-range shifts")
METRICS = ("query_delta_mse", "h1_nmse", "h5_nmse", "h10_nmse", "h20_nmse", "h50_nmse", "h100_nmse")


def save_json(path, value):
    def safe(x):
        if isinstance(x, dict):
            return {k: safe(v) for k, v in x.items()}
        if isinstance(x, list):
            return [safe(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return str(x)
        return x

    path.write_text(
        json.dumps(safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def archive_files(output, files):
    originals = {}
    for name, source in files.items():
        originals[source.as_posix()] = file_hash(source)
        if name.endswith(".gz"):
            (output / name).write_bytes(gzip.compress(source.read_bytes(), mtime=0))
        else:
            (output / name).write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    save_json(output / "original_file_hashes.json", originals)


def select_archive(run, data, output, protocol):
    checkpoints = []
    files = {name: run / name for name in ("selection_seal.json", "train_provenance.json")}
    files["protocol.json"] = Path("configs/cartpole_diversity.json")
    files["validation_manifest.json"] = data / "validation/manifest.json"
    files["validation_metrics.csv.gz"] = run / "validation_metrics.csv"
    for condition in protocol["conditions"]:
        files[f"{condition}_source_manifest.json"] = data / "source" / condition / "manifest.json"
        for seed in protocol["training_seeds"]:
            for method in ("maml", "pretrained"):
                folder = run / condition / f"seed_{seed}"
                checkpoint = torch.load(folder / f"{method}.pt", weights_only=True)
                checkpoint.pop("state_dict")
                assert checkpoint["unique_source_transitions"] == 10800
                expected_draws = 984000 if method == "maml" else 576000
                assert checkpoint["source_transition_draws"] == expected_draws
                assert checkpoint["outer_target_terms"] == (384000 if method == "maml" else 576000)
                checkpoints.append(checkpoint)
                files[f"{condition}_seed_{seed}_{method}_training.jsonl"] = (
                    folder / f"{method}_training.jsonl"
                )
    for seed in protocol["training_seeds"]:
        matched = [c for c in checkpoints if c["seed"] == seed]
        for key in ("initial_state_sha256", "task_schedule_sha256", "normalization_sha256"):
            assert len({r[key] for r in matched}) == 1
    assert len({c["normalization_sha256"] for c in checkpoints}) == 1
    assert len(read_csv(run / "validation_metrics.csv")) == 15120
    archive_files(output, files)
    save_json(output / "checkpoints.json", checkpoints)
    distributions = []
    for condition in protocol["conditions"]:
        layout = source_layout(protocol, condition)
        values = {
            key: np.array([r[key] for r in layout])
            for key in ("actuator_scale", "damping_addition")
        }
        weights = np.array([len(r["slots"]) for r in layout]) / 216
        row = {
            "condition": condition,
            "task_count": len(layout),
            "transitions": 10800,
            "support_transitions": 5400,
            "query_transitions": 5400,
        }
        for key, v in values.items():
            row.update(
                {
                    f"{key}_mean": float(np.sum(v * weights)),
                    f"{key}_variance": float(np.sum((v - np.sum(v * weights)) ** 2 * weights)),
                    f"{key}_min": float(v.min()),
                    f"{key}_max": float(v.max()),
                }
            )
        distributions.append(row)
    write_csv(output / "source_distribution.csv", distributions)
    exposure = []
    for seed in protocol["training_seeds"]:
        for condition in protocol["conditions"]:
            counts = defaultdict(int)
            for iteration in range(1, 1501):
                for parent, child in task_schedule(seed, iteration, 4):
                    counts[parent, child if condition == "tasks25" else 0] += 1
            exposure.extend(
                {
                    "condition": condition,
                    "seed": seed,
                    "parent": p,
                    "child": c,
                    "task_draws_per_method": n,
                }
                for (p, c), n in sorted(counts.items())
            )
    write_csv(output / "task_exposure.csv", exposure)
    print(
        "Verified twelve checkpoints: matched initialization, normalization, task schedules, and budgets"
    )
    for c in checkpoints:
        print(
            c["condition"],
            c["seed"],
            c["method"],
            c["best_iteration"],
            round(c["validation_score"], 6),
        )


def summarize(records):
    result = {k: float(np.mean([float(r[k]) for r in records])) for k in METRICS}
    errors = np.array([float(r[f"episode_h100_{i}"]) for r in records for i in range(8)])
    finite = np.isfinite(errors).all()
    result.update(
        h100_p95=float(np.quantile(errors, 0.95)) if finite else float("inf"),
        h100_max=float(errors.max()) if finite else float("inf"),
        h100_exceedance_fraction=float(np.mean((errors > 1) | ~np.isfinite(errors))),
        nonfinite_outcomes=int(np.count_nonzero(~np.isfinite(errors))),
    )
    return result


def plot(summary, output):
    lookup = {
        (r["condition"], r["method"], r["split"], int(r["budget"]), r["metric"]): r for r in summary
    }
    curves = (
        ("tasks9", "maml", "MAML: 9 tasks", "C0", "-"),
        ("tasks25", "maml", "MAML: 25 tasks", "C1", "-"),
        ("tasks9", "finetune", "Fine-tune: 9 tasks", "C0", "--"),
        ("tasks25", "finetune", "Fine-tune: 25 tasks", "C1", "--"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11))
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, (metric, ylabel) in enumerate(
            (
                ("h100_nmse", "H100 mean endpoint NMSE"),
                ("h100_p95", "H100 episode p95"),
                ("h100_max", "H100 episode maximum"),
            )
        ):
            ax = axes[row, col]
            for condition, method, label, color, style in curves:
                records = [lookup[condition, method, split, k, metric] for k in (20, 100, 200)]
                mean = np.array([r["mean"] for r in records])
                sd = np.array([r["sd"] for r in records])
                ax.plot(range(3), mean, marker="o", linestyle=style, color=color, label=label)
                ax.fill_between(
                    range(3), np.maximum(mean - sd, 1e-10), mean + sd, color=color, alpha=0.07
                )
            ax.set_xticks(range(3), (20, 100, 200))
            ax.set_xlabel("Support transitions")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
    fig.suptitle(
        "Fixed 10,800-transition source budget: 9 versus 25 tasks\n"
        "Three-seed mean +/- sample SD; three independent target support pools"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"diversity_comparison.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, metric, label in zip(
        axes,
        ("h100_nmse", "h100_p95", "h100_max"),
        ("H100 mean", "Episode p95", "Episode maximum"),
        strict=True,
    ):
        for seed in range(3):
            v = [
                lookup[c, "maml", "test_ood", 20, metric][f"seed_{seed}"]
                for c in ("tasks9", "tasks25")
            ]
            ax.plot((0, 1), v, marker="o", label=f"Seed {seed}")
        ax.set_xticks((0, 1), ("9 source tasks", "25 source tasks"))
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Primary contrast: MAML, out-of-range targets, K=20\nMatched training seeds; lower is better"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"primary_paired_seeds.{ext}", dpi=180)
    plt.close(fig)


def test_archive(run, data, output, protocol):
    meta = json.loads((run / "test_provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["git_dirty"] and not meta["smoke"]
    assert meta["output_hashes"]["test_metrics.csv"] == file_hash(run / "test_metrics.csv")
    rows = read_csv(run / "test_metrics.csv")
    keys = ("condition", "seed", "split", "environment", "pool", "budget", "method")
    assert len(rows) == len(grouped(rows, keys)) == 6048
    for row in rows:
        assert np.isclose(
            float(row["h100_nmse"]), np.mean([float(row[f"episode_h100_{i}"]) for i in range(8)])
        )
    invariant_checks = 0
    for records in grouped(
        [r for r in rows if r["method"].endswith("_frozen")],
        ("condition", "seed", "environment", "method"),
    ).values():
        assert len(records) == 9
        for metric in ("h10_nmse", "h100_nmse", *(f"episode_h100_{i}" for i in range(8))):
            assert len({r[metric] for r in records}) == 1
        invariant_checks += 1
    seed_rows = []
    fields = ("condition", "seed", "split", "budget", "method")
    for identity, records in grouped(rows, fields).items():
        seed_rows.append({**dict(zip(fields, identity, strict=True)), **summarize(records)})
    summary = []
    fields = ("condition", "split", "budget", "method")
    all_metrics = (
        *METRICS,
        "h100_p95",
        "h100_max",
        "h100_exceedance_fraction",
        "nonfinite_outcomes",
    )
    for identity, records in grouped(seed_rows, fields).items():
        assert len(records) == 3
        for metric in all_metrics:
            v = [r[metric] for r in records]
            summary.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(v)),
                    "sd": float(np.std(v, ddof=1)) if np.isfinite(v).all() else float("inf"),
                    **{f"seed_{r['seed']}": r[metric] for r in records},
                }
            )
    comparisons = []
    fields = ("seed", "split", "budget", "method")
    for identity, records in grouped(seed_rows, fields).items():
        arms = {r["condition"]: r for r in records}
        for metric in all_metrics:
            a, b = arms["tasks9"][metric], arms["tasks25"][metric]
            comparisons.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "tasks9": a,
                    "tasks25": b,
                    "difference": b - a,
                    "relative_change_percent": 100 * (b / a - 1) if a != 0 else "",
                }
            )
    pool_rows = []
    fields = ("condition", "seed", "split", "budget", "method", "pool")
    for identity, records in grouped(rows, fields).items():
        pool_rows.append({**dict(zip(fields, identity, strict=True)), **summarize(records)})
    for name, content in (
        ("seed_summary.csv", seed_rows),
        ("summary.csv", summary),
        ("paired_seed_contrasts.csv", comparisons),
        ("support_pool_summary.csv", pool_rows),
    ):
        write_csv(output / name, content)
    ood_rows = [r for r in rows if r["split"] == "test_ood" and r["budget"] == "20"]
    ood_tasks = []
    fields = ("condition", "seed", "environment", "method")
    for identity, records in grouped(ood_rows, fields).items():
        ood_tasks.append({**dict(zip(fields, identity, strict=True)), **summarize(records)})
    write_csv(output / "ood_k20_task_summary.csv", ood_tasks)
    paired_episodes = []
    specs = {s["id"]: s for s in protocol["test_environments"]["test_ood"]}
    for identity, records in grouped(
        [r for r in ood_rows if r["method"] == "maml"], ("seed", "environment", "pool")
    ).items():
        arms = {r["condition"]: r for r in records}
        assert len(arms) == 2
        seed, environment, pool = identity
        for episode in range(8):
            a, b = [float(arms[c][f"episode_h100_{episode}"]) for c in ("tasks9", "tasks25")]
            paired_episodes.append(
                {
                    "seed": seed,
                    "environment": environment,
                    "pool": pool,
                    "episode": episode,
                    "reset_stratum": episode % 4,
                    "actuator_scale": specs[environment]["actuator_scale"],
                    "damping_addition": specs[environment]["damping_addition"],
                    "tasks9_h100": a,
                    "tasks25_h100": b,
                    "difference": b - a,
                }
            )
    write_csv(output / "ood_k20_paired_episodes.csv", paired_episodes)
    archive_files(
        output,
        {
            "test_metrics.csv.gz": run / "test_metrics.csv",
            "test_provenance.json": run / "test_provenance.json",
            "test_manifest.json": data / "test/manifest.json",
        },
    )
    diagnostics = {
        "rows": len(rows),
        "episode_outcomes": len(rows) * 8,
        "frozen_invariance_cases": invariant_checks,
        "nonfinite_record_count": sum(int(r["h100_nonfinite"]) > 0 for r in rows),
        "test_seconds": meta["elapsed_seconds"],
        "selection_commit": meta["git_commit"],
        "worst_episode": max(
            (
                {
                    **{k: r[k] for k in keys},
                    "episode": i,
                    "h100_nmse": float(r[f"episode_h100_{i}"]),
                }
                for r in rows
                for i in range(8)
            ),
            key=lambda r: r["h100_nmse"],
        ),
    }
    save_json(output / "integrity.json", diagnostics)
    plot(summary, output)
    print(json.dumps(diagnostics, indent=2))
    for split in SPLITS:
        for k in ("20", "100", "200"):
            print(split, "K=" + k)
            for condition in protocol["conditions"]:
                match = [
                    r
                    for r in summary
                    if r["condition"] == condition
                    and r["split"] == split
                    and r["budget"] == k
                    and r["method"] == "maml"
                    and r["metric"] in ("h100_nmse", "h100_p95", "h100_max")
                ]
                print(
                    condition,
                    {r["metric"]: [round(r["mean"], 6), round(r["sd"], 6)] for r in match},
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "test"))
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_diversity_v1"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_diversity_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(Path("configs/cartpole_diversity.json").read_text())
    seal = json.loads((args.run / "selection_seal.json").read_text())
    verify_seal(seal, protocol, args.run, args.data)
    meta = json.loads((args.run / "train_provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert config_hash(meta["config"]) == config_hash(protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stage == "selection":
        select_archive(args.run, args.data, args.output, protocol)
    else:
        test_archive(args.run, args.data, args.output, protocol)
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )


if __name__ == "__main__":
    main()
