"""Archive and analyze the fixed Cartpole diagnostic matrix without test-set selection."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.adaptation import adapt, prediction_loss
from adaptive_world_models.data import load_dataset, transitions
from adaptive_world_models.evaluation import rollout_errors, support_batch
from adaptive_world_models.training import load_models

RUNS = [
    "cartpole_official_3seeds",
    "cartpole_coverage_300",
    "cartpole_coverage_1500",
    "cartpole_coverage_1500_retuned",
]
SPLITS = ["test_id", "test_composition", "test_ood"]
TITLES = ["Single-factor shifts", "Unseen combinations", "Out-of-range shifts"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(figure, output, name):
    figure.tight_layout()
    figure.savefig(output / f"{name}.png", dpi=180)
    figure.savefig(output / f"{name}.pdf")
    plt.close(figure)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("run", "seed", "split", "method", "support_budget", "horizon"))
        grouped[key].append(float(row["nmse"]))
    means = [
        dict(
            zip(("run", "seed", "split", "method", "support_budget", "horizon"), key, strict=True),
            nmse=float(np.mean(values)),
        )
        for key, values in grouped.items()
    ]
    grouped = defaultdict(list)
    for row in means:
        key = tuple(row[k] for k in ("run", "split", "method", "support_budget", "horizon"))
        grouped[key].append(row["nmse"])
    summary = [
        dict(
            zip(("run", "split", "method", "support_budget", "horizon"), key, strict=True),
            mean=float(np.mean(values)),
            sd=float(np.std(values, ddof=1)),
            n_seeds=len(values),
        )
        for key, values in grouped.items()
    ]
    return means, summary


def gap_decomposition(means):
    rows = []
    for run in RUNS:
        for split in SPLITS:
            for seed in ("0", "1", "2"):
                values = {
                    r["method"]: r["nmse"]
                    for r in means
                    if r["run"] == run
                    and r["split"] == split
                    and r["seed"] == seed
                    and r["support_budget"] == "100"
                    and r["horizon"] == "10"
                }
                initial_gap = values["maml_frozen"] - values["frozen"]
                maml_gain = values["maml_frozen"] - values["maml"]
                pooled_gain = values["frozen"] - values["finetune"]
                final_gap = values["maml"] - values["finetune"]
                assert np.isclose(initial_gap - maml_gain + pooled_gain, final_gap)
                rows.append(
                    {
                        "run": run,
                        "split": split,
                        "seed": seed,
                        "initialization_gap": initial_gap,
                        "maml_error_reduction": maml_gain,
                        "pooled_error_reduction": pooled_gain,
                        "final_gap": final_gap,
                    }
                )
    return rows


def adaptation_paths(source, data_dir):
    """Retrospective diagnostic curves only; never used to select settings."""
    config = read_json(source / "provenance.json")["config"]
    dataset, _ = load_dataset(data_dir, config, torch.device("cpu"))
    rows = []
    for seed in config["training"]["seeds"]:
        models = load_models(source / f"seed_{seed}", config, torch.device("cpu"))
        for split in SPLITS:
            for index, task in enumerate(dataset[split]):
                support = support_batch(task, 4, 100, config["evaluation"]["support_seed"] + index)
                query = transitions(task, 4, len(task["states"]))
                for method in ("pretrained", "maml"):
                    model = models[method]
                    for lr in (0.01, 0.05, 0.1):
                        for steps in (0, 1, 3, 5, 10, 20):
                            parameters = adapt(model, support, lr, steps)
                            errors = rollout_errors(model, parameters, task, 4, [1, 10], 20)
                            with torch.no_grad():
                                support_loss = float(prediction_loss(model, parameters, support))
                                query_loss = float(prediction_loss(model, parameters, query))
                            rows.append(
                                {
                                    "seed": seed,
                                    "split": split,
                                    "environment": task["id"],
                                    "method": method,
                                    "learning_rate": lr,
                                    "steps": steps,
                                    "support_delta_nmse": support_loss,
                                    "query_delta_nmse": query_loss,
                                    "query_state_nmse_h1": errors[1],
                                    "query_state_nmse_h10": errors[10],
                                }
                            )
    return rows


def sampled_coverage(source, data_dir):
    config = read_json(source / "provenance.json")["config"]
    dataset, _ = load_dataset(data_dir, config, torch.device("cpu"))
    rows = []
    for split in SPLITS:
        for index, task in enumerate(dataset[split]):
            pools = {
                "support_100": support_batch(
                    task, 4, 100, config["evaluation"]["support_seed"] + index
                ),
                "query_all": transitions(task, 4, len(task["states"])),
            }
            for partition, batch in pools.items():
                states = batch[0]
                rows.append(
                    {
                        "split": split,
                        "environment": task["id"],
                        "partition": partition,
                        "transitions": len(states),
                        "boundary_fraction_abs_x_gt_1_7": float(
                            (states[:, 0].abs() > 1.7).float().mean()
                        ),
                        "upright_fraction_cos_gt_0_8": float((states[:, 1] > 0.8).float().mean()),
                        "state_min": json.dumps(states.min(0).values.tolist()),
                        "state_max": json.dumps(states.max(0).values.tolist()),
                    }
                )
    return rows


def figures(summary, paths, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    methods = ["frozen", "finetune", "maml_frozen", "maml"]
    labels = ["Pooled\nfrozen", "Pooled\nadapted", "MAML\nfrozen", "MAML\nadapted"]
    for ax, split, title in zip(axes, SPLITS, TITLES, strict=True):
        records = {
            r["method"]: r
            for r in summary
            if r["run"] == RUNS[-1]
            and r["split"] == split
            and r["support_budget"] == "100"
            and r["horizon"] == "10"
        }
        ax.bar(
            labels,
            [records[m]["mean"] for m in methods],
            yerr=[records[m]["sd"] for m in methods],
            capsize=3,
            color=["#95b8db", "#2b6cb0", "#edbc8c", "#c66718"],
        )
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("10-step normalized state MSE")
    fig.suptitle(
        "1500 iterations, validation-retuned updates, 100 target transitions\nMean +/- SD over three training seeds"
    )
    save_figure(fig, output, "initialization_and_adaptation")

    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    metrics = ["support_delta_nmse", "query_delta_nmse", "query_state_nmse_h10"]
    ylabels = ["Support delta NMSE", "Query delta NMSE", "Query state NMSE (h=10)"]
    for column, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, metric in enumerate(metrics):
            ax = axes[row, column]
            for method, label in (("pretrained", "Pooled"), ("maml", "MAML")):
                selected = [
                    r
                    for r in paths
                    if r["split"] == split and r["method"] == method and r["learning_rate"] == 0.1
                ]
                steps = sorted({r["steps"] for r in selected})
                ax.plot(
                    steps,
                    [np.mean([r[metric] for r in selected if r["steps"] == s]) for s in steps],
                    marker="o",
                    label=label,
                )
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(ylabels[row])
            if row == 2:
                ax.set_xlabel("Target SGD steps")
    axes[0, -1].legend()
    fig.suptitle(
        "Retrospective adaptation diagnostics, learning rate 0.1, budget 100\nEnvironment and seed means; these test curves do not select hyperparameters"
    )
    save_figure(fig, output, "adaptation_diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_coverage_v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {args.output}")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    all_rows, coverage_rows, checkpoints, sources = [], [], [], []
    for run in RUNS:
        source = args.runs / run
        provenance = read_json(source / "provenance.json")
        assert provenance["status"] == "completed" and not provenance["git_dirty"]
        assert provenance["config"]["evaluation"]["support_seed"] == 0
        assert provenance["config"]["training"]["seeds"] == [0, 1, 2]
        rows = read_csv(source / "metrics.csv")
        assert len(rows) == 1728
        assert {r["seed"] for r in rows} == {"0", "1", "2"}
        assert all(np.isfinite(float(r["nmse"])) for r in rows)
        keys = [
            tuple(
                r[k]
                for k in ("seed", "split", "environment", "method", "support_budget", "horizon")
            )
            for r in rows
        ]
        assert len(keys) == len(set(keys))
        frozen = defaultdict(list)
        for r in rows:
            if r["method"] in ("maml_frozen", "frozen", "persistence"):
                assert int(r["adaptation_steps"]) == 0 and float(r["learning_rate"]) == 0
                frozen[
                    tuple(r[k] for k in ("seed", "split", "environment", "method", "horizon"))
                ].append(r["nmse"])
        assert all(len(set(values)) == 1 for values in frozen.values())
        all_rows.extend(dict(run=run, **r) for r in rows)
        destination = args.output / "runs" / run
        destination.mkdir(parents=True)
        for name in (
            "metrics.csv",
            "provenance.json",
            "adaptation_selection.json",
            "adaptation_curve.png",
            "adaptation_curve.pdf",
        ):
            shutil.copy2(source / name, destination / name)
        for path in source.glob("seed_*/*_training.jsonl"):
            (destination / path.parent.name).mkdir(exist_ok=True)
            shutil.copy2(path, destination / path.parent.name / path.name)
        for path in source.glob("seed_*/*.pt"):
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            checkpoints.append(
                {
                    "run": run,
                    "path": str(path.relative_to(source)),
                    "sha256": sha256(path),
                    "metadata": {k: v for k, v in checkpoint.items() if k != "state_dict"},
                    "normalization": {
                        k: checkpoint["state_dict"][k].tolist()
                        for k in ("state_mean", "state_std", "delta_mean", "delta_std")
                    },
                }
            )
        sources.append(
            {
                "run": run,
                "metrics_sha256": sha256(source / "metrics.csv"),
                "source_commit": provenance["git_commit"],
                "elapsed_seconds": provenance["elapsed_seconds"],
            }
        )
        if run in RUNS[:2]:
            for item in provenance["data_manifest"]["files"]:
                for partition in ("support", "query"):
                    c = item["coverage_" + partition]
                    coverage_rows.append(
                        {
                            "run": run,
                            "split": item["split"],
                            "environment": item["id"],
                            "partition": partition,
                            "transitions": c["transitions"],
                            "occupied_angle_bins": c["occupied_angle_bins_of_12"],
                            "upright_fraction": c["upright_fraction_cos_gt_0_8"],
                            "upper_half_fraction": c["upper_half_fraction"],
                            "angle_bin_counts": json.dumps(c["angle_bin_counts"]),
                        }
                    )
    means, summary = summarize(all_rows)
    write_csv(args.output / "seed_means.csv", means)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "gap_decomposition.csv", gap_decomposition(means))
    write_csv(args.output / "coverage.csv", coverage_rows)
    write_csv(
        args.output / "sampled_support_query_coverage.csv",
        sampled_coverage(args.runs / RUNS[2], args.data),
    )
    paths = adaptation_paths(args.runs / RUNS[2], args.data)
    write_csv(args.output / "adaptation_diagnostics.csv", paths)
    figures(summary, paths, args.output)
    legacy = read_csv(Path("results/cartpole_pilot_v1/metrics.csv"))
    replicated = [
        {k: v for k, v in r.items() if k != "run"}
        for r in all_rows
        if r["run"] == RUNS[0] and r["seed"] == "0" and r["method"] != "maml_frozen"
    ]
    assert replicated == legacy
    for run in RUNS[2:]:
        source_rows = [
            r
            for r in all_rows
            if r["run"] == run and r["method"] in ("maml_frozen", "frozen", "persistence")
        ]
        stripped = [{k: v for k, v in r.items() if k != "run"} for r in source_rows]
        if run == RUNS[2]:
            original_frozen = stripped
        else:
            assert stripped == original_frozen
    verification = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "sources": sources,
        "checks": {
            "finite_unique_metric_rows": True,
            "zero_updates_and_budget_invariance_for_frozen_controls": True,
            "clean_completed_source_runs": True,
            "three_training_seeds_with_fixed_target_support": True,
            "algebraic_gap_decomposition": True,
            "all_480_original_seed_zero_metric_rows_reproduced": True,
            "retuning_preserves_frozen_model_predictions": True,
        },
        "checkpoints": checkpoints,
        "interpretation": "Descriptive training-seed variability on fixed data; no significance claim. Diagnostic test curves do not select settings.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    print(
        f"Archived {len(all_rows)} metrics and {len(paths)} adaptation diagnostic rows to {args.output}"
    )


if __name__ == "__main__":
    main()
