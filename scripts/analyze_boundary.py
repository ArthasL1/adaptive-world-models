"""Archive and analyze the retained 9/17/25-task development diagnostic."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_diversity import (
    METRICS,
    SPLITS,
    TITLES,
    archive_files,
    grouped,
    read_csv,
    save_json,
    summarize,
    write_csv,
)

from adaptive_world_models.boundary import (
    CONDITIONS,
    boundary_layout,
    matched_training_audit,
    verify_new_seal,
)
from adaptive_world_models.config import config_hash
from adaptive_world_models.data import file_hash
from adaptive_world_models.diversity import source_layout, task_schedule

ALL_METRICS = (*METRICS, "h100_p95", "h100_max", "h100_exceedance_fraction", "nonfinite_outcomes")


def selection(run, output, protocol):
    checkpoints = matched_training_audit(run, protocol)
    assert len(checkpoints) == 18
    assert len(read_csv(run / "validation_metrics.csv")) == 7560
    files = {
        name: run / name
        for name in ("selection_seal.json", "train_provenance.json", "source_manifest.json")
    }
    files.update(
        {
            "protocol.json": Path("configs/cartpole_boundary.json"),
            "validation_metrics.csv.gz": run / "validation_metrics.csv",
            "validation_manifest.json": Path(protocol["retained_data"])
            / "validation/manifest.json",
        }
    )
    for seed in protocol["training_seeds"]:
        for method in ("maml", "pretrained"):
            files[f"tasks17_seed_{seed}_{method}_training.jsonl"] = (
                run / "tasks17" / f"seed_{seed}" / f"{method}_training.jsonl"
            )
    archive_files(output, files)
    save_json(output / "checkpoints.json", checkpoints)
    distribution, exposure = [], []
    for condition in CONDITIONS:
        layout = (
            boundary_layout(protocol)
            if condition == "tasks17"
            else source_layout(protocol, condition)
        )
        weights = np.array([len(r["slots"]) for r in layout]) / 216
        row = {
            "condition": condition,
            "task_count": len(layout),
            "transitions": 10800,
            "support_transitions": 5400,
            "query_transitions": 5400,
        }
        for key in ("actuator_scale", "damping_addition"):
            values = np.array([r[key] for r in layout])
            mean = float(np.sum(values * weights))
            row.update(
                {
                    f"{key}_mean": mean,
                    f"{key}_variance": float(np.sum((values - mean) ** 2 * weights)),
                    f"{key}_min": float(values.min()),
                    f"{key}_max": float(values.max()),
                }
            )
        distribution.append(row)
        for seed in protocol["training_seeds"]:
            counts = {(r["parent"], r["child"]): 0 for r in layout}
            for iteration in range(1, 1501):
                for parent, child in task_schedule(seed, iteration, 4):
                    child = child if (parent, child) in counts else 0
                    counts[parent, child] += 1
            exposure.extend(
                {
                    "condition": condition,
                    "seed": seed,
                    "parent": p,
                    "child": c,
                    "task_draws_per_method": n,
                }
                for (p, c), n in counts.items()
            )
    write_csv(output / "source_distribution.csv", distribution)
    write_csv(output / "task_exposure.csv", exposure)
    for seed in protocol["training_seeds"]:
        for parent in range(9):
            totals = [
                sum(
                    r["task_draws_per_method"]
                    for r in exposure
                    if r["seed"] == seed and r["parent"] == parent and r["condition"] == c
                )
                for c in CONDITIONS
            ]
            assert len(set(totals)) == 1
    print(
        "Matched all eighteen checkpoints: source data, initialization, normalization, schedules, budgets."
    )
    for r in checkpoints:
        if r["condition"] == "tasks17":
            print(r["seed"], r["method"], r["best_iteration"], r["validation_score"])


def plots(summary, output):
    lookup = {
        (r["condition"], r["method"], r["split"], r["budget"], r["metric"]): r for r in summary
    }
    labels = (
        ("h100_nmse", "H100 mean endpoint NMSE"),
        ("h100_p95", "H100 episode p95"),
        ("h100_max", "H100 episode maximum"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (metric, label) in zip(axes, labels, strict=True):
        for seed in range(3):
            values = [
                lookup[c, "maml", "test_ood", "20", metric][f"seed_{seed}"] for c in CONDITIONS
            ]
            ax.plot(range(3), values, marker="o", label=f"Seed {seed}")
        ax.set_xticks(range(3), ("9 tasks", "17 tasks", "25 tasks"))
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "MAML: out-of-range shifts, 20 support transitions\nRetained diagnostic targets; paired training seeds; lower is better"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"primary_paired_seeds.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11))
    curves = [(c, "maml", f"MAML: {c[5:]} tasks", f"C{i}", "-") for i, c in enumerate(CONDITIONS)]
    curves.append(("tasks17", "finetune", "Fine-tune: 17 tasks", "0.35", "--"))
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, (metric, label) in enumerate(labels):
            ax = axes[row, col]
            for condition, method, legend, color, style in curves:
                values = [lookup[condition, method, split, k, metric] for k in ("20", "100", "200")]
                means = np.array([v["mean"] for v in values])
                sd = np.array([v["sd"] for v in values])
                ax.plot(range(3), means, marker="o", color=color, linestyle=style, label=legend)
                ax.fill_between(
                    range(3), np.maximum(means - sd, 1e-10), means + sd, color=color, alpha=0.07
                )
            ax.set_xticks(range(3), (20, 100, 200))
            ax.set_xlabel("Support transitions")
            ax.set_ylabel(label)
            ax.set_title(title)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
    fig.suptitle(
        "Fixed 10,800-transition source budget: 9 / 17 / 25 tasks\nRetained diagnostic set; three-seed mean +/- sample SD"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"boundary_comparison.{ext}", dpi=180)
    plt.close(fig)


def results(run, output, protocol):
    meta = json.loads((run / "evaluate_provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["git_dirty"] and not meta["smoke"]
    assert meta["exact_historical_replay_rows"] == 6048
    assert meta["output_hashes"]["test_metrics.csv"] == file_hash(run / "test_metrics.csv")
    rows = read_csv(run / "test_metrics.csv")
    keys = ("condition", "seed", "split", "environment", "pool", "budget", "method")
    assert len(rows) == len(grouped(rows, keys)) == 9072
    for r in rows:
        assert np.isclose(
            float(r["h100_nmse"]), np.mean([float(r[f"episode_h100_{i}"]) for i in range(8)])
        )
    invariant = 0
    for records in grouped(
        [r for r in rows if r["method"].endswith("_frozen")],
        ("condition", "seed", "environment", "method"),
    ).values():
        assert len(records) == 9
        for metric in ("h10_nmse", "h100_nmse", *(f"episode_h100_{i}" for i in range(8))):
            assert len({r[metric] for r in records}) == 1
        invariant += 1
    fields = ("condition", "seed", "split", "budget", "method")
    seed_rows = [
        {**dict(zip(fields, identity, strict=True)), **summarize(records)}
        for identity, records in grouped(rows, fields).items()
    ]
    summary = []
    fields = ("condition", "split", "budget", "method")
    for identity, records in grouped(seed_rows, fields).items():
        assert len(records) == 3
        for metric in ALL_METRICS:
            values = [r[metric] for r in records]
            summary.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    **{f"seed_{r['seed']}": r[metric] for r in records},
                }
            )
    comparisons = []
    fields = ("seed", "split", "budget", "method")
    for identity, records in grouped(seed_rows, fields).items():
        arms = {r["condition"]: r for r in records}
        for baseline in ("tasks9", "tasks25"):
            for metric in ALL_METRICS:
                a, b = arms[baseline][metric], arms["tasks17"][metric]
                comparisons.append(
                    {
                        **dict(zip(fields, identity, strict=True)),
                        "baseline": baseline,
                        "metric": metric,
                        "baseline_value": a,
                        "tasks17_value": b,
                        "difference": b - a,
                        "relative_change_percent": 100 * (b / a - 1) if a != 0 else "",
                    }
                )
    pool_fields = ("condition", "seed", "split", "budget", "method", "pool")
    pool_rows = [
        {**dict(zip(pool_fields, identity, strict=True)), **summarize(records)}
        for identity, records in grouped(rows, pool_fields).items()
    ]
    ood_rows = [r for r in rows if r["split"] == "test_ood" and r["budget"] == "20"]
    fields = ("condition", "seed", "environment", "method")
    task_rows = [
        {**dict(zip(fields, identity, strict=True)), **summarize(records)}
        for identity, records in grouped(ood_rows, fields).items()
    ]
    episodes = []
    specs = {r["id"]: r for r in protocol["test_environments"]["test_ood"]}
    for identity, records in grouped(
        [r for r in ood_rows if r["method"] == "maml"], ("seed", "environment", "pool")
    ).items():
        arms = {r["condition"]: r for r in records}
        assert len(arms) == 3
        seed, environment, pool = identity
        for episode in range(8):
            values = {c: float(arms[c][f"episode_h100_{episode}"]) for c in CONDITIONS}
            episodes.append(
                {
                    "seed": seed,
                    "environment": environment,
                    "pool": pool,
                    "episode": episode,
                    "reset_stratum": episode % 4,
                    **{k: specs[environment][k] for k in ("actuator_scale", "damping_addition")},
                    **values,
                    "difference_vs_9": values["tasks17"] - values["tasks9"],
                    "difference_vs_25": values["tasks17"] - values["tasks25"],
                }
            )
    for name, content in (
        ("seed_summary.csv", seed_rows),
        ("summary.csv", summary),
        ("paired_seed_contrasts.csv", comparisons),
        ("support_pool_summary.csv", pool_rows),
        ("ood_k20_task_summary.csv", task_rows),
        ("ood_k20_paired_episodes.csv", episodes),
    ):
        write_csv(output / name, content)
    archive_files(
        output,
        {
            "test_metrics.csv.gz": run / "test_metrics.csv",
            "evaluate_provenance.json": run / "evaluate_provenance.json",
            "test_manifest.json": Path(protocol["retained_data"]) / "test/manifest.json",
        },
    )
    diagnostics = {
        "interpretation": protocol["interpretation"],
        "rows": len(rows),
        "episode_outcomes": len(rows) * 8,
        "frozen_invariance_cases": invariant,
        "exact_historical_replay_rows": 6048,
        "nonfinite_record_count": sum(int(r["h100_nonfinite"]) > 0 for r in rows),
        "evaluation_seconds": meta["elapsed_seconds"],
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
    plots(summary, output)
    print(json.dumps(diagnostics, indent=2))
    for r in summary:
        if r["method"] == "maml" and r["metric"] in ("h100_nmse", "h100_p95", "h100_max"):
            print(
                r["condition"],
                r["split"],
                r["budget"],
                r["metric"],
                round(r["mean"], 6),
                round(r["sd"], 6),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selection", "results"))
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_boundary_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(Path("configs/cartpole_boundary.json").read_text())
    seal = json.loads((args.run / "selection_seal.json").read_text())
    verify_new_seal(seal, protocol, args.run)
    meta = json.loads((args.run / "train_provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert config_hash(meta["config"]) == config_hash(protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    (selection if args.stage == "selection" else results)(args.run, args.output, protocol)
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )


if __name__ == "__main__":
    main()
