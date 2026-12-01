"""Independently reconstruct geometry metrics from local trace arrays."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/reacher_geometry_v1")
OUTPUT = Path("outputs/reacher_geometry_v1")


def records(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run():
    provenance = json.loads((ROOT / "provenance.json").read_text())
    for path, expected in provenance["input_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    for path, expected in provenance["output_hashes"].items():
        assert hashlib.sha256((OUTPUT / path).read_bytes()).hexdigest() == expected, path
    with gzip.open(ROOT / "metrics.csv.gz", "rt", newline="") as f:
        archived = list(csv.DictReader(f))
    fields = (
        "seed",
        "collection",
        "environment",
        "group",
        "budget",
        "method",
        "adaptation",
        "mode",
    )
    reference = {tuple(r[k] for k in fields): r for r in archived}
    cells, curves = defaultdict(list), defaultdict(list)
    count = 0
    for seed in range(3):
        ids = records(OUTPUT / f"seed_{seed}_trace_index.csv")
        with np.load(OUTPUT / f"seed_{seed}_traces.npz", allow_pickle=False) as data:
            for identity, terms in zip(ids, data["terms"], strict=True):
                old = reference[tuple(identity[k] for k in fields)]
                for name, actual in (
                    ("teacher_nmse", terms[..., 1].mean()),
                    ("rollout_auc", terms[..., 0].mean()),
                    ("h100_nmse", terms[:, -1, 0].mean()),
                    ("h100_velocity_nmse", terms[:, -1, 3].mean()),
                    ("h100_circle_defect", terms[:, -1, 4].mean()),
                ):
                    assert float(old[name]) == float(actual), (identity, name)
                for episode in range(8):
                    assert float(old[f"episode_h100_{episode}"]) == float(terms[episode, -1, 0])
                cellkey = tuple(identity[k] for k in fields if k != "environment")
                cells[cellkey].extend(terms[:, -1, 0].astype(float).tolist())
                curvekey = (
                    identity["seed"],
                    identity["group"],
                    identity["budget"],
                    identity["method"],
                    identity["adaptation"],
                    identity["mode"],
                )
                curves[curvekey].append(terms[..., 0].mean(0))
                count += 1
    for row in records(ROOT / "seed_collection_summary.csv"):
        key = tuple(row[k] for k in fields if k != "environment")
        assert np.isclose(float(row["h100_nmse"]), np.mean(cells[key]), rtol=1e-7)
        assert float(row["h100_p95"]) == float(np.quantile(cells[key], 0.95))
    summary = records(ROOT / "summary.csv")
    lookup = {
        (r["group"], r["budget"], r["method"], r["adaptation"], r["mode"], r["metric"]): float(
            r["mean"]
        )
        for r in summary
    }
    ratios = []
    for method in ("maml", "finetune"):
        for budget in (20, 100):
            item = {"method": method, "budget": budget}
            for mode in ("output_projection", "recursive_projection"):
                for metric in ("h100_nmse", "h100_p95", "h100_velocity_nmse"):
                    key = ("ood", str(budget), method, "selected")
                    item[f"{mode}_{metric}_ratio"] = (
                        lookup[*key, mode, metric] / lookup[*key, "raw", metric]
                    )
            ratios.append(item)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    colors = {"raw": "#595959", "output_projection": "#a58a2b", "recursive_projection": "#6c3a86"}
    for row, method in enumerate(("maml", "finetune")):
        for col, budget in enumerate((20, 100)):
            ax = axes[row, col]
            for mode, color in colors.items():
                values = np.stack(
                    [
                        np.mean(
                            curves[str(s), "ood", str(budget), method, "selected", mode], axis=0
                        )
                        for s in range(3)
                    ]
                )
                mean, sd = values.mean(0), values.std(0, ddof=1)
                ax.plot(np.arange(1, 101), mean, label=mode.replace("_", " "), color=color)
                ax.fill_between(np.arange(1, 101), mean - sd, mean + sd, color=color, alpha=0.10)
            ax.set_title(
                f"{'MAML' if method == 'maml' else 'Pretraining + fine-tuning'}, K={budget}"
            )
            ax.set_ylabel("State NMSE")
            ax.grid(alpha=0.2)
            ax.set_xlabel("Open-loop prediction horizon")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Out-of-range validation: fixed-model angular projection\nMean and descriptive SD across three training seeds",
        fontsize=12,
    )
    fig.tight_layout()
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=False)
    fig.savefig(figures / "validation_rollouts.png", dpi=180)
    fig.savefig(figures / "validation_rollouts.pdf")
    plt.close(fig)
    audit = {
        "status": "passed",
        "records_reconstructed": count,
        "input_and_trace_hashes_verified": True,
        "cell_p95_reconstructed": True,
        "report_and_slides_unchanged": True,
        "ood_ratios": ratios,
    }
    (ROOT / "independent_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    run()
