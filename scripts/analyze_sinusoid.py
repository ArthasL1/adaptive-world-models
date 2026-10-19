"""Verify and archive the sine positive control without hiding unfavorable tasks."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.func import functional_call

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_alignment import read_csv, read_json, sha256, write_csv

from adaptive_world_models.sinusoid import SineRegressor, adapt_tasks, batch, load_evaluation

METHODS = ["maml", "pretrained", "pretrained_support", "random_init"]
LABELS = ["MAML", "Pooled: all labels", "Pooled: support only", "Random initialization"]


def figures(summary, source, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, protocol in enumerate(("paper_rate", "validation_rate")):
        for col, budget in enumerate((5, 10, 20)):
            ax = axes[row, col]
            for method, label in zip(METHODS, LABELS, strict=True):
                rows = sorted(
                    [
                        r
                        for r in summary
                        if r["protocol"] == protocol
                        and r["method"] == method
                        and r["budget"] == budget
                    ],
                    key=lambda r: r["step"],
                )
                x = np.array([r["step"] for r in rows])
                y = np.array([r["mean"] for r in rows])
                sd = np.array([r["sd"] for r in rows])
                line = ax.plot(x, np.where(np.isfinite(y), y, np.nan), marker=".", label=label)[0]
                finite = np.isfinite(y) & np.isfinite(sd)
                lower, upper = np.full_like(y, np.nan), np.full_like(y, np.nan)
                lower[finite] = np.maximum(y[finite] - sd[finite], 1e-8)
                upper[finite] = y[finite] + sd[finite]
                ax.fill_between(x, lower, upper, alpha=0.12, color=line.get_color())
                if not np.isfinite(y).all():
                    ax.text(
                        0.03,
                        0.95,
                        "Nonfinite outcomes retained in tables",
                        transform=ax.transAxes,
                        fontsize=7,
                        va="top",
                    )
            ax.set_yscale("log")
            displayed = np.concatenate([line.get_ydata() for line in ax.lines])
            positive = displayed[np.isfinite(displayed) & (displayed > 0)]
            ax.set_ylim(bottom=float(positive.min()) * 0.5)
            ax.set_title(
                f"K={budget}; {'fixed alpha=0.01' if row == 0 else 'validation-selected alpha'}",
                fontsize=10,
            )
            ax.set_xlabel("Support gradient updates")
            ax.grid(alpha=0.2)
            if col == 0:
                ax.set_ylabel("Held-out function MSE")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle(
        "Sine regression: 600 shared held-out functions, mean +/- training-seed SD\nLearning rates selected on separate validation functions at update 5"
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"adaptation_curves.{extension}", dpi=180)
    plt.close(fig)

    test = load_evaluation(source / "data", "test")
    selected = read_json(source / "seed_0/adaptation_selection.json")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, method in enumerate(("maml", "pretrained")):
        model = SineRegressor()
        model.load_state_dict(
            torch.load(source / f"seed_0/{method}.pt", weights_only=True)["state_dict"]
        )
        support = batch(test["support_x"][:3, :5], test["support_y"][:3, :5])
        rate = selected[method]["5"]["learning_rate"]
        fast = adapt_tasks(model, support, rate, 5)
        x = torch.linspace(-5, 5, 201).reshape(1, -1, 1).expand(3, -1, -1)
        with torch.no_grad():
            before = model(x, x[..., :0]).numpy()
            after = functional_call(model, fast, (x, x[..., :0])).numpy()
        for col in range(3):
            ax = axes[row, col]
            amplitude, phase = test["identities"][col].tolist()
            ax.plot(
                x[col, :, 0],
                amplitude * np.sin(x[col, :, 0].numpy() - phase),
                color="black",
                linestyle="--",
                label="True function",
            )
            ax.plot(x[col, :, 0], before[col, :, 0], alpha=0.6, label="Before updates")
            ax.plot(x[col, :, 0], after[col, :, 0], label="After 5 updates")
            ax.scatter(
                support[0][col, :, 0],
                support[2][col, :, 0],
                color="purple",
                s=18,
                label="5 support points",
                zorder=5,
            )
            ax.set_title(
                f"{'MAML' if method == 'maml' else 'Pooled: all labels'}; task {col}; alpha={rate:g}",
                fontsize=9,
            )
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.grid(alpha=0.2)
    axes[0, -1].legend(fontsize=7)
    fig.suptitle(
        "Predeclared examples: training seed 0, test task indices 0/1/2\nDense grid is illustrative; reported metrics use independent saved query points"
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"example_functions.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/sinusoid_reproduction_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    provenance = read_json(args.run / "provenance.json")
    assert provenance["status"] == "completed" and not provenance["git_dirty"]
    config = provenance["config"]
    assert config["training"]["seeds"] == [0, 1, 2]
    metadata = read_json(args.run / "training_metadata.json")
    inputs, seed_rows, pairs, validation_rows = [], [], [], []
    curves, archived_curves = {}, {}
    for record in provenance["data_manifest"].values():
        path = args.run / "data" / record["path"]
        assert sha256(path) == record["sha256"]
    for name in ("provenance.json", "training_metadata.json"):
        shutil.copy2(args.run / name, args.output / name)
        inputs.append({"path": name, "sha256": sha256(args.output / name)})
    for seed in (0, 1, 2):
        records = metadata[str(seed)]
        assert len({r["sample_stream_sha256"] for r in records.values()}) == 1
        assert all(r["iteration"] == config["training"]["iterations"] for r in records.values())
        source, destination = args.run / f"seed_{seed}", args.output / f"seed_{seed}"
        destination.mkdir()
        selection = read_json(source / "adaptation_selection.json")
        validation = read_json(source / "validation_metrics.json")
        validation_rows.extend(validation)
        for method in METHODS:
            for budget in config["evaluation"]["budgets"]:
                candidates = [
                    r
                    for r in validation
                    if r["method"] == method and r["budget"] == budget and r["step"] == 5
                ]
                winner = min(candidates, key=lambda r: (float(r["mse"]), r["learning_rate"]))
                assert winner["learning_rate"] == selection[method][str(budget)]["learning_rate"]
        for path in source.iterdir():
            if path.suffix == ".jsonl" or path.name == "adaptation_selection.json":
                shutil.copy2(path, destination / path.name)
                inputs.append(
                    {
                        "path": str((destination / path.name).relative_to(args.output)).replace(
                            "\\", "/"
                        ),
                        "sha256": sha256(path),
                    }
                )
        with np.load(source / "test_curves.npz", allow_pickle=False) as archive:
            for method in METHODS:
                for protocol in ("paper_rate", "validation_rate"):
                    task_rows = []
                    for budget in config["evaluation"]["budgets"]:
                        values = archive[f"{method}__{budget}__{protocol}"]
                        assert values.shape == (600, 11)
                        curves[seed, method, budget, protocol] = values.copy()
                        for task, values_by_step in enumerate(values):
                            task_rows.append(
                                {
                                    "task": task,
                                    "budget": budget,
                                    **{
                                        f"mse_{step}": format(float(value), ".9g")
                                        for step, value in enumerate(values_by_step)
                                    },
                                }
                            )
                        for step in range(11):
                            errors = values[:, step].astype(np.float64)
                            seed_rows.append(
                                {
                                    "seed": seed,
                                    "method": method,
                                    "budget": budget,
                                    "protocol": protocol,
                                    "step": step,
                                    "mse": float(errors.mean()),
                                    "median_mse": float(np.median(errors)),
                                    "p95_mse": float(np.quantile(errors, 0.95))
                                    if np.isfinite(errors).all()
                                    else float("inf"),
                                    "nonfinite_tasks": int(np.count_nonzero(~np.isfinite(errors))),
                                    "tasks": len(errors),
                                }
                            )
                    curve_path = destination / f"{method}_{protocol}_tasks.csv"
                    write_csv(curve_path, task_rows)
                    restored = read_csv(curve_path)
                    for budget in config["evaluation"]["budgets"]:
                        records = [r for r in restored if int(r["budget"]) == budget]
                        assert [int(r["task"]) for r in records] == list(range(600))
                        values = np.array(
                            [[float(r[f"mse_{s}"]) for s in range(11)] for r in records],
                            dtype=np.float32,
                        )
                        np.testing.assert_array_equal(
                            values, curves[seed, method, budget, protocol]
                        )
                    archived_curves[curve_path.relative_to(args.output).as_posix()] = sha256(
                        curve_path
                    )
        for method in ("pretrained", "pretrained_support"):
            for budget in config["evaluation"]["budgets"]:
                for protocol in ("paper_rate", "validation_rate"):
                    a = curves[seed, "maml", budget, protocol][:, 5].astype(np.float64)
                    b = curves[seed, method, budget, protocol][:, 5].astype(np.float64)
                    pairs.append(
                        {
                            "seed": seed,
                            "budget": budget,
                            "protocol": protocol,
                            "baseline": method,
                            "maml_mse": float(a.mean()),
                            "baseline_mse": float(b.mean()),
                            "maml_minus_baseline": float((a - b).mean()),
                            "maml_task_wins": int(np.count_nonzero(a < b)),
                            "tasks": len(a),
                        }
                    )
    summary = []
    for method in METHODS:
        for budget in config["evaluation"]["budgets"]:
            for protocol in ("paper_rate", "validation_rate"):
                for step in range(11):
                    rows = [
                        r
                        for r in seed_rows
                        if r["method"] == method
                        and r["budget"] == budget
                        and r["protocol"] == protocol
                        and r["step"] == step
                    ]
                    values = np.array([r["mse"] for r in rows])
                    summary.append(
                        {
                            "method": method,
                            "budget": budget,
                            "protocol": protocol,
                            "step": step,
                            "mean": float(values.mean()),
                            "sd": float(values.std(ddof=1))
                            if np.isfinite(values).all()
                            else float("inf"),
                            "n_seeds": len(values),
                            "nonfinite_tasks": sum(r["nonfinite_tasks"] for r in rows),
                        }
                    )
    for name, rows in (
        ("seed_metrics.csv", seed_rows),
        ("summary.csv", summary),
        ("paired_comparisons.csv", pairs),
        ("validation_metrics.csv", validation_rows),
    ):
        write_csv(args.output / name, rows)
    figures(summary, args.run, args.output)
    verification = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "helper_script_sha256": sha256(Path(__file__).with_name("analyze_alignment.py")),
        "source_commit": provenance["git_commit"],
        "archived_input_hashes": inputs,
        "archived_curve_hashes": archived_curves,
        "raw_curve_hashes": {
            str(p.relative_to(args.run)).replace("\\", "/"): sha256(p)
            for p in args.run.glob("seed_*/test_curves.npz")
        },
        "checkpoint_hashes": {
            str(p.relative_to(args.run)).replace("\\", "/"): sha256(p)
            for p in args.run.glob("seed_*/*.pt")
        },
        "checks": {
            "clean_completed_source": True,
            "matched_source_streams": True,
            "validation_only_rate_selection": True,
            "fixed_final_checkpoints": True,
            "data_hashes_verified": True,
            "all_task_curves_lossless_float32_csv_roundtrip": True,
        },
        "per_seed_metric_rows": len(seed_rows),
        "interpretation": "Known-task-family positive control, not universal MAML superiority or exact TensorFlow numeric replication.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"Archived {len(seed_rows)} per-seed metric rows and all 600-task error curves.")


if __name__ == "__main__":
    main()
