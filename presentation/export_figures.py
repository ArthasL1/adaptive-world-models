"""Export projection-sized scientific figures from completed experiment summaries.

The plotting conventions follow scripts/analyze_sinusoid.py and
scripts/analyze_cartpole_fairness.py. No training or evaluation runs here.
The two manuscript figures are embedded directly, without rerendering.
"""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figures"
ASSETS = ROOT / "presentation" / "template_assets"
TEMPLATE = Path("D:/CUHK/Template/ppt-template/2025-cuda-ppt.pptx")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    sine_path = "results/sinusoid_reproduction_v1/summary.csv"
    cart_path = "results/cartpole_fairness_v1/test/summary.csv"
    sine = read(sine_path)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.65), sharey=True)
    plotted = []
    for ax, k in zip(axes, [5, 10, 20], strict=True):
        for method, label, color in [
            ("maml", "MAML", "#0072B2"),
            ("pretrained", "Pretraining + FT", "#D55E00"),
        ]:
            rows = sorted(
                [
                    r
                    for r in sine
                    if int(r["budget"]) == k
                    and r["protocol"] == "validation_rate"
                    and r["method"] == method
                    and int(r["step"]) <= 5
                ],
                key=lambda r: int(r["step"]),
            )
            assert len(rows) == 6
            x = np.array([int(r["step"]) for r in rows])
            y = np.array([float(r["mean"]) for r in rows])
            sd = np.array([float(r["sd"]) for r in rows])
            ax.plot(x, y, marker="o", markersize=4, color=color, label=label, linewidth=2)
            ax.fill_between(x, np.maximum(0, y - sd), y + sd, color=color, alpha=0.14)
            plotted += [{"figure": "sine_adaptation", **r} for r in rows]
        ax.set(title=f"K = {k}", xlabel="Support gradient updates", xticks=range(6))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Held-out function MSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "sine_adaptation")

    cart = read(cart_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.65))
    for ax, metric, title in zip(
        axes, ["h100_nmse", "h100_p95"], ["K = 100: mean", "K = 100: p95"], strict=True
    ):
        for j, (method, label, color) in enumerate(
            [("maml", "MAML", "#0072B2"), ("pooled164", "Matched pretraining + FT", "#D55E00")]
        ):
            rows = [
                next(
                    r
                    for r in cart
                    if r["method"] == method
                    and r["candidate"] == "selected"
                    and r["budget"] == "100"
                    and r["metric"] == metric
                    and r["group"] == group
                )
                for group in ["single", "composition", "ood"]
            ]
            ax.bar(
                np.arange(3) + (j - 0.5) * 0.32,
                [float(r["mean"]) for r in rows],
                width=0.30,
                yerr=[float(r["sd"]) for r in rows],
                capsize=3,
                label=label,
                color=color,
            )
            plotted += [{"figure": "cartpole_fairness", **r} for r in rows]
        ax.set_xticks(range(3), ["Single", "Combination", "Out of range"])
        ax.set(title=title, ylabel="H100 state NMSE", ylim=(0, None))
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "cartpole_fairness")

    expected_assets = {
        "ppt/media/image3.png": (
            "cover_background.png",
            "612de0d2d072a7a1bd1d739b7889433917c1eb4e3ecdf88b36c30c4bb6593cb9",
        ),
        "ppt/media/image2.png": (
            "cuhk_logo.png",
            "11c85b6db0be5a60d3ce3104f33d9f7d802b9f13851505e395fd2dc6984b96c2",
        ),
    }
    with ZipFile(TEMPLATE) as archive:
        for original, (name, expected) in expected_assets.items():
            content = archive.read(original)
            assert hashlib.sha256(content).hexdigest() == expected
            (ASSETS / name).write_bytes(content)
    sources = [
        sine_path,
        cart_path,
        "scripts/analyze_sinusoid.py",
        "scripts/analyze_cartpole_fairness.py",
        "results/sinusoid_reproduction_v1/adaptation_curves.png",
        "results/cartpole_fairness_v1/test_analysis/fairness_summary.png",
        "paper/figures/training_budget.png",
        "paper/figures/reacher_rollouts.png",
    ]
    manifest = {
        "template": {
            "path": str(TEMPLATE),
            "sha256": digest(TEMPLATE),
            "size_px": [960, 600],
            "font": "Palatino Linotype",
            "purple": "#722C72",
            "gold": "#C69422",
        },
        "sources": {p: digest(ROOT / p) for p in sources},
        "generated_figures": {
            "sine_adaptation": {
                "source": sine_path,
                "view": "Validation-selected rates, updates 0-5, K=5/10/20, MAML and matched-label pooled pretraining",
                "uncertainty": "Training-seed mean plus/minus sample SD",
                "scale": "Linear MSE, zero baseline",
            },
            "cartpole_fairness": {
                "source": cart_path,
                "view": "K=100, every task group, H100 mean and p95, MAML and pooled164",
                "uncertainty": "Sample SD across trained seeds after collection averaging",
                "scale": "Separate zero-baseline axes for mean and p95",
            },
        },
        "direct_manuscript_figures": [
            "paper/figures/training_budget.png",
            "paper/figures/reacher_rollouts.png",
        ],
        "new_experiments": False,
        "plotted_records": plotted,
        "outputs": {
            str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
            for p in [
                *sorted(OUT.glob("*.png")),
                *sorted(OUT.glob("*.pdf")),
                *sorted(ASSETS.glob("*.png")),
            ]
        },
    }
    (ROOT / "presentation/figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"figures_exported": 2, "manuscript_figures_reused": 2, "plotted_records": len(plotted)}
        )
    )


if __name__ == "__main__":
    main()
