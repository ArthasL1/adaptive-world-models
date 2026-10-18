"""Small, exportable scientific figures from recorded evaluation rows."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(csv_path: Path, output: Path) -> Path:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    labels = {
        "maml": "MAML",
        "finetune": "Pretrain + fine-tune",
        "frozen": "Frozen",
        "maml_frozen": "MAML, no updates",
        "random_init": "Random init + adapt",
        "persistence": "Persistence",
    }
    titles = {
        "test_id": "Held-out single-factor shifts",
        "test_composition": "Unseen combinations",
        "test_ood": "Out-of-range shifts",
    }
    for axis, (split, title) in zip(axes, titles.items(), strict=True):
        for method, label in labels.items():
            selected = [
                row
                for row in rows
                if row["split"] == split and row["method"] == method and int(row["horizon"]) == 10
            ]
            budgets = sorted({int(row["support_budget"]) for row in selected})
            if not budgets:
                continue
            seeds = sorted({row["seed"] for row in selected})
            seed_means = np.asarray(
                [
                    [
                        np.mean(
                            [
                                float(row["nmse"])
                                for row in selected
                                if int(row["support_budget"]) == budget and row["seed"] == seed
                            ]
                        )
                        for budget in budgets
                    ]
                    for seed in seeds
                ]
            )
            averages = seed_means.mean(0)
            line = axis.plot(
                budgets,
                averages,
                marker="o",
                label=label,
                linestyle="--" if method in ("frozen", "maml_frozen") else "-",
            )[0]
            if len(seeds) > 1:
                spread = seed_means.std(0, ddof=1)
                axis.fill_between(
                    budgets,
                    np.maximum(averages - spread, 1e-9),
                    averages + spread,
                    alpha=0.12,
                    color=line.get_color(),
                )
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Target transitions")
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("10-step normalized state MSE")
    axes[-1].legend(fontsize=7)
    figure.suptitle("Cartpole diagnostic: environment means; shading = training-seed SD")
    figure.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "adaptation_curve.png"
    figure.savefig(path, dpi=180)
    figure.savefig(output / "adaptation_curve.pdf")
    plt.close(figure)
    return path
