"""Audit and summarize independent support and privileged identification diagnostics."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_alignment import read_csv, sha256, write_csv
from scipy.stats import spearmanr

from adaptive_world_models.identification_run import select_ridge

SPLITS = ("test_single", "test_composition", "test_ood")
TITLES = (
    "Single-factor development tasks",
    "Combination development tasks",
    "Out-of-range development tasks",
)
METHODS = ("maml", "finetune", "ridge_head", "maml_frozen", "pooled_frozen")
METRICS = ("query_delta_mse", "probe_nmse", "h10_nmse", "start_h10_nmse", "h100_nmse")


def grouped(rows, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return groups


def summarize(records):
    output = {k: float(np.mean([float(r[k]) for r in records])) for k in METRICS}
    values = np.array([float(r[f"episode_h100_{i}"]) for r in records for i in range(8)])
    output.update(
        h100_p95=float(np.quantile(values, 0.95)) if np.isfinite(values).all() else float("inf"),
        h100_max=float(np.max(values)) if np.isfinite(values).all() else float("inf"),
        h100_exceedance_fraction=float(np.mean((values > 1) | ~np.isfinite(values))),
        nonfinite_outcomes=int(np.count_nonzero(~np.isfinite(values))),
    )
    return output


def figures(summary, physical, output):
    lookup = {(r["method"], r["split"], r["budget"], r["metric"]): r for r in summary}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, metric in enumerate(("h10_nmse", "h100_nmse")):
            ax = axes[row, col]
            for method, label in (
                ("maml", "MAML"),
                ("finetune", "Fine-tuning"),
                ("ridge_head", "Ridge residual head"),
            ):
                entries = [lookup[method, split, str(k), metric] for k in (20, 100, 200)]
                means = np.array([r["mean"] for r in entries])
                sd = np.array([r["sd"] for r in entries])
                ax.plot(range(3), means, marker="o", label=label)
                ax.fill_between(range(3), np.maximum(means - sd, 1e-9), means + sd, alpha=0.12)
            ax.set_xticks(range(3), (20, 100, 200))
            ax.set_xlabel("Support transitions")
            ax.set_ylabel(metric.replace("_nmse", " NMSE").upper())
            ax.set_title(title)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle(
        "Independent support collections: existing learned models\nMean +/- three-training-seed SD; three new support pools; fixed query episodes"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"learned_comparison.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, split, title in zip(axes, SPLITS, TITLES, strict=True):
        for method, label in (
            ("maml", "MAML"),
            ("finetune", "Fine-tuning"),
            ("ridge_head", "Ridge head"),
        ):
            value = lookup[method, split, "100", "h100_nmse"]["mean"]
            ax.bar(label, max(value, 1e-16))
        records = [r for r in physical if r["split"] == split and r["budget"] == "100"]
        for method, label in (("h100_nmse", "ID*"), ("oracle_h100_nmse", "Oracle*")):
            ax.bar(
                label, max(float(np.mean([float(r[method]) for r in records])), 1e-16), color="gray"
            )
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_ylabel("H100 endpoint NMSE (log scale)")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(
        "K=100: privileged physical references diagnose information availability\n*Exact simulator structure; not matched learned baselines or additional training seeds"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"privileged_reference.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    meta = json.loads((args.run / "provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    for name, checksum in meta["output_hashes"].items():
        assert sha256(args.run / name) == checksum
    scores = read_csv(args.run / "ridge_validation.csv")
    assert len(scores) == 1890
    converted = [
        {
            **r,
            "seed": int(r["seed"]),
            "budget": int(r["budget"]),
            "penalty": float(r["penalty"]),
            "h10_nmse": float(r["h10_nmse"]),
        }
        for r in scores
    ]
    selection = json.loads((args.run / "selection.json").read_text())
    assert select_ridge(converted) == selection["selections"]
    assert selection["validation_sha256"] == sha256(args.run / "ridge_validation.csv")
    assert selection["checkpoint_hashes"] == meta["checkpoint_hashes"]
    assert selection["code_hashes"] == meta["code_hashes"]
    learned = read_csv(args.run / "learned_metrics.csv")
    physical = read_csv(args.run / "physical_metrics.csv")
    coverage = read_csv(args.run / "coverage.csv")
    assert (
        len(learned)
        == len(grouped(learned, ("seed", "method", "environment", "pool", "budget")))
        == 3780
    )
    assert len(physical) == len(grouped(physical, ("environment", "pool", "budget"))) == 252
    assert len(coverage) == 252
    historical = []
    for path in Path("results/cartpole_revalidation_v1/test").glob("*.csv"):
        historical.extend(read_csv(path))
    frozen = {
        (r["seed"], r["method"], r["environment"], r["budget"]): r
        for r in historical
        if r["strategy"] == "frozen"
    }
    reproduced = 0
    for r in learned:
        if r["method"] not in ("maml_frozen", "pooled_frozen"):
            continue
        method = "maml" if r["method"] == "maml_frozen" else "pretrained"
        earlier = frozen[r["seed"], method, r["environment"], r["budget"]]
        for metric in ("h10_nmse", "h100_nmse", *(f"episode_h100_{i}" for i in range(8))):
            assert float(r[metric]) == float(earlier[metric])
        reproduced += 1
    assert reproduced == 1512
    for r in learned:
        if r["method"] == "ridge_head":
            assert (
                float(r["ridge_penalty"])
                == selection["selections"][f"{r['seed']}/{r['budget']}"]["penalty"]
            )
    args.output.mkdir(parents=True)
    for name in meta["output_hashes"]:
        shutil.copy2(args.run / name, args.output / name)
    shutil.copy2(args.run / "provenance.json", args.output / "provenance.json")
    seed_fields = ("seed", "method", "split", "budget")
    seed_rows = [
        {**dict(zip(seed_fields, k, strict=True)), **summarize(v)}
        for k, v in grouped(learned, seed_fields).items()
    ]
    summary = []
    for key, records in grouped(seed_rows, ("method", "split", "budget")).items():
        assert len(records) == 3
        for metric in (*METRICS, "h100_p95", "h100_max", "h100_exceedance_fraction"):
            values = [r[metric] for r in records]
            summary.append(
                {
                    **dict(zip(("method", "split", "budget"), key, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "training_seeds": 3,
                }
            )
    pool_fields = (*seed_fields, "pool")
    pools = [
        {**dict(zip(pool_fields, k, strict=True)), **summarize(v)}
        for k, v in grouped(learned, pool_fields).items()
    ]
    task_fields = (*seed_fields, "environment")
    tasks = [
        {**dict(zip(task_fields, k, strict=True)), **summarize(v)}
        for k, v in grouped(learned, task_fields).items()
    ]
    physics_summary = []
    for (split, budget), records in grouped(physical, ("split", "budget")).items():
        gain = [abs(float(r["estimated_gain"]) - float(r["true_gain"])) for r in records]
        damping = [abs(float(r["estimated_damping"]) - float(r["true_damping"])) for r in records]
        physics_summary.append(
            {
                "split": split,
                "budget": budget,
                "cases": len(records),
                "optimizer_successes": sum(r["optimizer_success"] == "True" for r in records),
                "gain_mae": float(np.mean(gain)),
                "gain_max_error": max(gain),
                "damping_mae": float(np.mean(damping)),
                "damping_max_error": max(damping),
                "h10_nmse": float(np.mean([float(r["h10_nmse"]) for r in records])),
                "h100_nmse": float(np.mean([float(r["h100_nmse"]) for r in records])),
                "oracle_h100_nmse": float(np.mean([float(r["oracle_h100_nmse"]) for r in records])),
            }
        )
    for name, records in (
        ("seed_summary.csv", seed_rows),
        ("summary.csv", summary),
        ("pool_summary.csv", pools),
        ("task_summary.csv", tasks),
        ("physical_summary.csv", physics_summary),
    ):
        write_csv(args.output / name, records)
    associations = []
    for split in SPLITS:
        inputs = [r for r in coverage if r["split"] == split and r["budget"] == "100"]
        for method in ("maml", "finetune", "ridge_head"):
            distance = [float(r["query_support_distance_mean"]) for r in inputs]
            error = [
                float(
                    np.mean(
                        [
                            float(v["h100_nmse"])
                            for v in learned
                            if v["method"] == method
                            and v["environment"] == r["environment"]
                            and v["pool"] == r["pool"]
                            and v["budget"] == "100"
                        ]
                    )
                )
                for r in inputs
            ]
            associations.append(
                {
                    "split": split,
                    "method": method,
                    "budget": 100,
                    "task_pool_cases": len(inputs),
                    "spearman_rho": float(spearmanr(distance, error).statistic),
                    "interpretation": "Exploratory association; task parameters, trajectories, and pooled repeats are confounded; no significance claim.",
                }
            )
    write_csv(args.output / "coverage_associations.csv", associations)
    figures(summary, physical, args.output)
    verification = {
        "source_commit": meta["git_commit"],
        "analysis_sha256": sha256(Path(__file__)),
        "raw_hashes": meta["output_hashes"],
        "counts": {
            "ridge_validation": len(scores),
            "learned": len(learned),
            "physical": len(physical),
            "support_cases": len(coverage),
        },
        "recomputed_selection": True,
        "exact_historical_frozen_rows": reproduced,
        "nonfinite_learned_h100_outcomes": sum(r["nonfinite_outcomes"] for r in seed_rows),
        "interpretation": "Development diagnosis; three trained seeds and three new support pools; physical methods are privileged deterministic references.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(json.dumps(verification["counts"]))


if __name__ == "__main__":
    main()
