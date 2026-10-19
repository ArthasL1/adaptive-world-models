"""Summarize repeated-support diagnostics while separating training-seed variability."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_alignment import read_csv, read_json, sha256, write_csv

METRICS = [
    "support_delta_mse",
    "query_delta_mse",
    "h1_nmse",
    "h10_nmse",
    "h100_nmse",
    "parameter_update_norm",
    "support_gradient_norm",
    "cosine_full_support",
    "cosine_query_one_step",
    "cosine_query_h10",
    "angle_histogram_l1_to_query",
    "upright_fraction",
]
SPLITS = ["validation", "test_id", "test_composition", "test_ood"]
TITLES = [
    "Validation",
    "Single-factor development",
    "Combination development",
    "Out-of-range development",
]


def aggregate(rows):
    keys = ("seed", "method", "split", "budget", "learning_rate", "step")
    groups = defaultdict(list)
    for r in rows:
        for cohort in (
            ["original_support", "ten_support_draws"]
            if r["support_resample"] == "0"
            else ["ten_support_draws"]
        ):
            groups[(cohort, *(r[k] for k in keys))].append(r)
    seeds = [
        {
            "cohort": key[0],
            **dict(zip(keys, key[1:], strict=True)),
            **{m: float(np.mean([float(r[m]) for r in records])) for m in METRICS},
        }
        for key, records in groups.items()
    ]
    summary = []
    groups = defaultdict(list)
    for r in seeds:
        groups[tuple(r[k] for k in ("cohort", *keys[1:]))].append(r)
    for key, records in groups.items():
        for metric in METRICS:
            values = [r[metric] for r in records]
            summary.append(
                {
                    **dict(zip(("cohort", *keys[1:]), key, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "n_seeds": len(records),
                }
            )
    return seeds, summary


def paired_budgets(rows):
    fields = ("seed", "method", "split", "support_resample", "learning_rate", "step")
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r[k] for k in fields)][r["budget"]].append(r)
    result = []
    for key, budgets in groups.items():
        for after in ("100", "200"):
            for metric in ("h10_nmse", "h100_nmse", "query_delta_mse"):
                a = float(np.mean([float(r[metric]) for r in budgets["20"]]))
                b = float(np.mean([float(r[metric]) for r in budgets[after]]))
                result.append(
                    {
                        **dict(zip(fields, key, strict=True)),
                        "contrast": f"20_to_{after}",
                        "metric": metric,
                        "before": a,
                        "after": b,
                        "difference": b - a,
                    }
                )
    return result


def figures(summary, output):
    def select(cohort, method, split, budget, rate, step, metric):
        return next(
            r
            for r in summary
            if r["cohort"] == cohort
            and r["method"] == method
            and r["split"] == split
            and r["budget"] == str(budget)
            and float(r["learning_rate"]) == rate
            and r["step"] == str(step)
            and r["metric"] == metric
        )

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for column, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, metric in enumerate(("h10_nmse", "h100_nmse")):
            ax = axes[row, column]
            for method, label, color in (
                ("maml", "MAML", "C0"),
                ("pretrained", "Fine-tuning", "C1"),
            ):
                for cohort, style in (("original_support", "--"), ("ten_support_draws", "-")):
                    values = [
                        select(cohort, method, split, k, 0.1, 20, metric) for k in (20, 100, 200)
                    ]
                    ax.plot(
                        range(3),
                        [r["mean"] for r in values],
                        marker="o",
                        linestyle=style,
                        color=color,
                        label=f"{label}: {'original draw' if style == '--' else '10-draw mean'}",
                    )
            ax.set_title(title, fontsize=9)
            ax.set_xticks(range(3), [20, 100, 200])
            ax.set_xlabel("Support transitions")
            ax.grid(alpha=0.2)
            if column == 0:
                ax.set_ylabel(metric.replace("_nmse", " NMSE"))
    axes[0, -1].legend(fontsize=7)
    fig.suptitle(
        "Support resampling at original alpha=0.1, 20 updates\nThree trained seeds; solid lines average ten support draws before averaging seeds"
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"support_resampling.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    steps = [0, 1, 3, 5, 10, 20]
    for row, method in enumerate(("maml", "pretrained")):
        for column, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
            ax = axes[row, column]
            for k, color in zip((20, 100, 200), ("C0", "C1", "C2"), strict=True):
                for rate, style in ((0.1, "-"), (0.01, "--")):
                    ax.plot(
                        steps,
                        [
                            select("ten_support_draws", method, split, k, rate, s, "h10_nmse")[
                                "mean"
                            ]
                            for s in steps
                        ],
                        color=color,
                        linestyle=style,
                        label=f"K={k}, alpha={rate}",
                    )
            ax.set_title(f"{'MAML' if method == 'maml' else 'Fine-tuning'}\n{title}", fontsize=9)
            ax.set_xlabel("Gradient updates")
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
            if column == 0:
                ax.set_ylabel("H10 NMSE")
    axes[0, -1].legend(fontsize=6)
    fig.suptitle(
        "Update-scale sensitivity: means over ten support draws and three trained seeds\nBoth rates were fixed before diagnosis; neither is a newly selected deployment setting"
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"update_sensitivity.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_budget_diagnostic_v1"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/cartpole_multistep_single"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    metadata = read_json(args.run / "provenance.json")
    assert metadata["status"] == "completed" and not metadata["git_dirty"] and not metadata["smoke"]
    assert metadata["protocol"]["training_seeds"] == [0, 1, 2]
    assert metadata["protocol"]["support_resamples"] == list(range(10))
    rows = read_csv(args.run / "metrics.csv")
    assert len(rows) == 21600
    identity = (
        "seed",
        "method",
        "split",
        "environment",
        "support_resample",
        "budget",
        "learning_rate",
        "step",
    )
    assert len({tuple(r[k] for k in identity) for r in rows}) == len(rows)
    lookup = {
        (r["seed"], r["method"], r["environment"], r["budget"]): r
        for r in rows
        if r["support_resample"] == "0" and r["learning_rate"] == "0.1" and r["step"] == "20"
    }
    checks = 0
    for filename, horizons in (("metrics.csv", ("1", "10")), ("stability.csv", ("100",))):
        for r in read_csv(args.baseline / filename):
            if r["method"] not in ("maml", "finetune") or r["horizon"] not in horizons:
                continue
            method = "maml" if r["method"] == "maml" else "pretrained"
            actual = lookup[r["seed"], method, r["environment"], r["support_budget"]]
            assert float(actual[f"h{r['horizon']}_nmse"]) == float(r["nmse"])
            checks += 1
    assert checks == 336
    archived_metrics = {}
    for seed in (0, 1, 2):
        destination = args.output / f"seed_{seed}"
        destination.mkdir()
        for method in ("maml", "pretrained"):
            for split in SPLITS:
                write_csv(
                    destination / f"{method}_{split}_metrics.csv",
                    [
                        r
                        for r in rows
                        if r["seed"] == str(seed) and r["split"] == split and r["method"] == method
                    ],
                )
                path = destination / f"{method}_{split}_metrics.csv"
                archived_metrics[path.relative_to(args.output).as_posix()] = sha256(path)
    shutil.copy2(args.run / "provenance.json", args.output / "provenance.json")
    seeds, summary = aggregate(rows)
    for name, records in (
        ("seed_means.csv", seeds),
        ("summary.csv", summary),
        ("paired_budget_changes.csv", paired_budgets(rows)),
    ):
        write_csv(args.output / name, records)
    figures(summary, args.output)
    verification = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "helper_script_sha256": sha256(Path(__file__).with_name("analyze_alignment.py")),
        "source_commit": metadata["git_commit"],
        "raw_metrics_sha256": sha256(args.run / "metrics.csv"),
        "archived_metrics_hashes": archived_metrics,
        "baseline_metrics_sha256": sha256(args.baseline / "metrics.csv"),
        "baseline_stability_sha256": sha256(args.baseline / "stability.csv"),
        "exactly_reproduced_baseline_rows": checks,
        "diagnostic_rows": len(rows),
        "nonfinite_h100_episodes": sum(int(r["h100_nonfinite_episodes"]) for r in rows),
        "checks": {
            "completed_clean_run": True,
            "exact_original_support_reproduction": True,
            "unique_expected_diagnostic_rows": True,
        },
        "interpretation": "Repeated supports on fixed validation/development environments are not independent training seeds or a new final test.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"Verified {checks} original metrics and archived {len(rows)} diagnostic rows.")


if __name__ == "__main__":
    main()
