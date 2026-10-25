"""Build manuscript tables and figures from preserved experiment archives."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCES = [
    "results/sinusoid_reproduction_v1/summary.csv",
    "results/cartpole_replication_v1/summary.csv",
    "results/cartpole_conservative_v1/summary.csv",
    "results/reacher_budget_v1/test/summary.csv",
    "results/reacher_budget_v1/analysis/paired_comparisons.csv",
    "results/reacher_budget_v1/analysis/test_group_curves.csv.gz",
    "configs/cartpole_diversity.json",
    "configs/reacher_pilot.json",
    "results/cartpole_fairness_v1/test/summary.csv",
    "results/cartpole_fairness_v1/test_analysis/paired_comparisons.csv",
    "results/cartpole_fairness_v1/test_analysis/global_worst.csv",
    "results/cartpole_fairness_v1/validation/selection_seal.json",
    "results/cartpole_fairness_v1/validation/training_audit.json",
]


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lookup(rows, **fields):
    found = [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]
    assert len(found) == 1, (fields, len(found))
    return found[0]


def fmt(row, sd=True):
    return f"{float(row['mean']):.3f}" + (rf" $\pm$ {float(row['sd']):.3f}" if sd else "")


def save_table(name, lines, columns, header):
    contents = [
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (PAPER / "tables" / name).write_text("\n".join(contents) + "\n", encoding="utf-8")


def main():
    for sub in ("figures", "tables"):
        (PAPER / sub).mkdir(exist_ok=True, parents=True)
    sine = read(SOURCES[0])
    cp = read(SOURCES[1])
    reach = read(SOURCES[3])
    lines = []
    for k in (5, 10, 20):
        a = lookup(sine, method="maml", budget=k, protocol="validation_rate", step=5)
        b = lookup(sine, method="pretrained", budget=k, protocol="validation_rate", step=5)
        pct = 100 * (1 - float(a["mean"]) / float(b["mean"]))
        lines.append(rf"{k} & {fmt(a)} & {fmt(b)} & {pct:.1f}\% \\")
    save_table("sine.tex", lines, "rrrr", r"$K$ & MAML & Pooled + fine-tuning & MAML reduction")
    lines = []
    for group, label in (
        ("single", "Single"),
        ("composition", "Combination"),
        ("ood", "Out of range"),
    ):
        for k in (20, 100):
            rows = [
                lookup(
                    cp,
                    condition="tasks9",
                    split=f"test_{group}",
                    budget=k,
                    method=m,
                    metric="h100_nmse",
                )
                for m in ("maml_frozen", "maml", "pooled_frozen", "finetune")
            ]
            lines.append(
                rf"{label} & {k} & {fmt(rows[0], False)} & {fmt(rows[1])} & {fmt(rows[2], False)} & {fmt(rows[3])} \\"
            )
    save_table(
        "cartpole.tex",
        lines,
        "lrrrrr",
        r"Group & $K$ & MAML frozen & MAML adapted & Pooled frozen & Fine-tuned",
    )
    fairness = read("results/cartpole_fairness_v1/test/summary.csv")
    lines = []
    for k in (20, 100):
        for group, label in (
            ("single", "Single"),
            ("composition", "Combination"),
            ("ood", "Out of range"),
        ):
            for metric, display in (("h100_nmse", "Mean"), ("h100_p95", "p95")):
                values = [
                    lookup(
                        fairness,
                        group=group,
                        budget=k,
                        method=m,
                        candidate="selected",
                        metric=metric,
                    )
                    for m in ("maml", "pooled96", "pooled164")
                ]
                lines.append(
                    rf"{k} & {label} & {display} & {fmt(values[0])} & {fmt(values[1])} & {fmt(values[2])} \\"
                )
    save_table(
        "cartpole_fairness.tex", lines, "rllrrr", r"$K$ & Group & Metric & MAML & FT96 & FT164"
    )
    lines = []
    for k in (20, 100):
        for g, label in (
            ("single", "Single"),
            ("composition", "Combination"),
            ("ood", "Out of range"),
        ):
            for m, name in (("maml", "MAML"), ("finetune", "FT")):
                old = lookup(
                    reach,
                    arm="updates300",
                    group=g,
                    budget=k,
                    method=m,
                    candidate="selected",
                    metric="h100_nmse",
                )
                new = lookup(
                    reach,
                    arm="updates1500",
                    group=g,
                    budget=k,
                    method=m,
                    candidate="selected",
                    metric="h100_nmse",
                )
                tail = lookup(
                    reach,
                    arm="updates1500",
                    group=g,
                    budget=k,
                    method=m,
                    candidate="selected",
                    metric="h100_p95",
                )
                lines.append(rf"{k} & {label} & {name} & {fmt(old)} & {fmt(new)} & {fmt(tail)} \\")
    save_table(
        "reacher.tex",
        lines,
        "rllrrr",
        r"$K$ & Group & Method & 300 H100 & 1,500 H100 & 1,500 p95",
    )

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = ("#0072B2", "#D55E00", "#009E73")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), layout="constrained")
    for ax, method, title in zip(
        axes, ("maml", "pretrained"), ("MAML", "Pooled pretraining"), strict=True
    ):
        for seed, color in enumerate(colors):
            name = f"results/reacher_budget_v1/validation/seed_{seed}_{method}_training.jsonl"
            SOURCES.append(name)
            records = [json.loads(x) for x in (ROOT / name).read_text().splitlines()]
            x = np.array([r["iteration"] for r in records])
            y = np.array([r["validation_post_adaptation_nmse"] for r in records])
            best = int(y.argmin())
            ax.plot(x, y, color=color, linewidth=1.1, label=f"Seed {seed}")
            ax.plot(x[best], y[best], "o", color=color, markersize=4)
        ax.axvline(300, color="0.3", linestyle=":", linewidth=1)
        ax.set(title=title, xlabel="Source optimizer updates", ylabel="Validation H100 NMSE")
        ax.grid(alpha=0.15)
    axes[0].legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / "figures" / f"training_budget.{ext}", dpi=220)
    plt.close(fig)

    with gzip.open(ROOT / SOURCES[5], "rt") as f:
        curves = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.25), layout="constrained")
    for ax, k in zip(axes, (20, 100), strict=True):
        for m, color in (("maml", colors[0]), ("finetune", colors[1])):
            for variant, style in (("frozen", "--"), ("selected", "-")):
                subset = [
                    r
                    for r in curves
                    if r["arm"] == "updates1500"
                    and r["group"] == "ood"
                    and r["budget"] == str(k)
                    and r["method"] == m
                    and r["candidate"] == variant
                ]
                values = np.array(
                    [
                        [float(r["recursive_nmse"]) for r in subset if r["step"] == str(h)]
                        for h in range(1, 101)
                    ]
                )
                assert values.shape == (100, 9)
                label = ("MAML" if m == "maml" else "Pooled") + (
                    " frozen" if variant == "frozen" else " adapted"
                )
                ax.plot(
                    range(1, 101),
                    values.mean(1),
                    color=color,
                    linestyle=style,
                    linewidth=1.3,
                    label=label,
                )
        ax.set(title=f"Out of range, K={k}", xlabel="Open-loop horizon", ylabel="State NMSE")
        ax.grid(alpha=0.15)
    axes[0].legend(frameon=False, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / "figures" / f"reacher_rollouts.{ext}", dpi=220)
    plt.close(fig)

    training = []
    for seed in range(3):
        for method, expected in (("maml", 984000), ("pretrained", 576000)):
            p = ROOT / f"outputs/cartpole_diversity_v1/tasks9/seed_{seed}/{method}.pt"
            d = torch.load(p, weights_only=True)
            assert d["source_transition_draws"] == expected
            training.append(
                {
                    "domain": "Cartpole",
                    "method": method,
                    "seed": seed,
                    "source_transition_draws": expected,
                    "outer_target_terms": d["outer_target_terms"],
                    "checkpoint_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
            )
    matched_training = []
    for seed in range(3):
        path = ROOT / f"outputs/cartpole_fairness_v1/training/seed_{seed}/pooled164/model.pt"
        matched = torch.load(path, weights_only=True)
        reference = torch.load(
            ROOT / f"outputs/cartpole_diversity_v1/tasks9/seed_{seed}/maml.pt", weights_only=True
        )
        assert matched["source_transition_draws"] == reference["source_transition_draws"] == 984000
        assert matched["initial_state_sha256"] == reference["initial_state_sha256"]
        assert matched["task_schedule_sha256"] == reference["task_schedule_sha256"]
        for name in ("state_mean", "state_std", "delta_mean", "delta_std"):
            assert torch.equal(matched["state_dict"][name], reference["state_dict"][name])
        matched_training.append(
            {
                "seed": seed,
                "method": "pooled164",
                "source_transition_draws": 984000,
                "outer_target_terms": matched["outer_target_terms"],
                "initialization_task_schedule_and_normalization_match": True,
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "date": "2026-10-25",
        "status": "Report updated after the sealed Cartpole exposure-matched control",
        "source_hashes": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES},
        "cartpole_training_exposure": training,
        "cartpole_matched_training_exposure": matched_training,
        "caution": "Equal unique data and optimizer updates do not imply equal source draws or computation.",
    }
    (PAPER / "evidence_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "tables": 4,
                "figures": 2,
                "source_files": len(SOURCES),
                "cartpole_checkpoints_verified": len(training) + len(matched_training),
            }
        )
    )


if __name__ == "__main__":
    main()
