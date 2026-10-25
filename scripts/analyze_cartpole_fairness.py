"""Reconstruct archived errors and paired exposure comparisons without selecting on test."""

import argparse
import hashlib
import json

import matplotlib
import numpy as np
import torch

from adaptive_world_models.cartpole_fairness import (
    ARCHIVE,
    DATA,
    PROTOCOL,
    ROOT,
    load_validation,
    test_config,
)
from adaptive_world_models.conservative import read_csv
from adaptive_world_models.evaluation import support_batch
from adaptive_world_models.reacher_revalidation import (
    METRICS,
    grouped,
    read_gzip,
    summarize,
    tree_hashes,
)
from adaptive_world_models.replication import verify_dataset_identity, write_csv
from adaptive_world_models.revalidation import save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def verify(role):
    archive, raw = ARCHIVE / role, ROOT / role
    rows = read_gzip(archive / "records.csv.gz")
    meta = json.loads((archive / "provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["git_dirty"] and not meta["smoke"]
    assert tree_hashes(raw) == meta["raw_hashes"]
    count, finite = 0, 0
    for seed in (0, 1, 2):
        records = [r for r in rows if int(r["seed"]) == seed]
        with np.load(raw / f"seed_{seed}_traces.npz", allow_pickle=False) as arrays:
            values = arrays["values"]
        assert values.shape == (len(records), 8, 100, 2) and np.isfinite(values).all()
        assert np.array_equal(values[:, :, 0, 0], values[:, :, 0, 1])
        metrics = {
            "teacher_nmse": values[..., 1].mean((1, 2)),
            "rollout_auc": values[..., 0].mean((1, 2)),
            **{f"h{h}_nmse": values[:, :, h - 1, 0].mean(1) for h in (1, 10, 50, 100)},
            **{f"episode_h100_{e}": values[:, e, -1, 0] for e in range(8)},
        }
        for name, expected in metrics.items():
            np.testing.assert_allclose(
                [float(r[name]) for r in records], expected, rtol=1e-6, atol=1e-9
            )
        count += len(records)
        finite += values[..., 0].size
    cells, seeds, summaries = summarize(rows)
    for name, rebuilt in (("cells", cells), ("seeds", seeds), ("summary", summaries)):
        stored = read_csv(archive / f"{name}.csv")
        assert len(stored) == len(rebuilt)
        for a, b in zip(stored, rebuilt, strict=True):
            for key, value in b.items():
                if isinstance(value, (float, int)):
                    assert np.isclose(float(a[key]), value, rtol=1e-12, atol=1e-12), (name, key)
                else:
                    assert a[key] == str(value), (name, key)
    p = json.loads(PROTOCOL.read_text())
    datasets = (
        load_validation()
        if role == "validation"
        else [
            verify_dataset_identity(DATA / f"collection_{c}", test_config(p, c))[0]
            for c in range(3)
        ]
    )
    supports = read_csv(archive / "supports.csv")
    for row in supports:
        dataset = datasets[int(row["collection"])]
        task = next(t for ts in dataset.values() for t in ts if t["id"] == row["environment"])
        batch = support_batch(task, 4, int(row["budget"]), int(row["sample_seed"]))
        digest = hashlib.sha256(b"".join(x.numpy().tobytes() for x in batch)).hexdigest()
        assert row["sha256"] == digest
    if role == "test":
        assert meta["data_hashes"] == tree_hashes(DATA)
        for items in grouped(rows, ("seed", "collection", "environment", "method")).values():
            frozen = [r for r in items if r["candidate"] == "frozen"]
            assert len(frozen) == 2
            assert all(frozen[0][k] == frozen[1][k] for k in metrics)
    return (
        rows,
        cells,
        summaries,
        {
            "role": role,
            "records_reconstructed": count,
            "finite_episode_steps": finite,
            "support_hashes_recomputed": len(supports),
            "summary_rows_rebuilt": len(summaries),
        },
    )


def comparisons(rows, cells):
    result = []
    contrasts = [
        ("exposure_selected", ("pooled164", "selected"), ("pooled96", "selected")),
        ("exposure_fixed_adaptation", ("pooled164", "fixed96"), ("pooled96", "selected")),
        ("retuning_new_pooled", ("pooled164", "selected"), ("pooled164", "fixed96")),
        ("exposure_legacy", ("pooled164", "legacy"), ("pooled96", "legacy")),
        ("maml_vs_matched", ("maml", "selected"), ("pooled164", "selected")),
        ("maml_vs_old", ("maml", "selected"), ("pooled96", "selected")),
        *[
            (f"adaptation_{m}", (m, "selected"), (m, "frozen"))
            for m in ("maml", "pooled96", "pooled164")
        ],
    ]
    for name, treatment, reference in contrasts:
        for group in ("single", "composition", "ood"):
            for budget in (20, 100):

                def matching(values, arm, group=group, budget=budget):
                    return [
                        r
                        for r in values
                        if (r["method"], r["candidate"]) == arm
                        and r["group"] == group
                        and int(r["budget"]) == budget
                    ]

                a = sorted(
                    matching(cells, treatment), key=lambda r: (int(r["seed"]), int(r["collection"]))
                )
                b = sorted(
                    matching(cells, reference), key=lambda r: (int(r["seed"]), int(r["collection"]))
                )
                assert len(a) == len(b) == 9
                for metric in METRICS:
                    av = np.array([r[metric] for r in a]).reshape(3, 3)
                    bv = np.array([r[metric] for r in b]).reshape(3, 3)
                    result.append(
                        {
                            "contrast": name,
                            "group": group,
                            "budget": budget,
                            "metric": metric,
                            "treatment_mean": float(av.mean()),
                            "reference_mean": float(bv.mean()),
                            "reduction_percent": float(100 * (1 - av.mean() / bv.mean())),
                            "seed_wins": int((av.mean(1) < bv.mean(1)).sum()),
                            "collection_wins": int((av.mean(0) < bv.mean(0)).sum()),
                            "cell_wins": int((av < bv).sum()),
                        }
                    )
    worst = []
    for key, items in grouped(rows, ("group", "budget", "method", "candidate")).items():
        worst.append(
            {
                **dict(zip(("group", "budget", "method", "candidate"), key, strict=True)),
                "global_worst_episode": max(
                    float(r[f"episode_h100_{e}"]) for r in items for e in range(8)
                ),
            }
        )
    return result, worst


def plot(summary, destination):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for row, k in enumerate((20, 100)):
        for col, metric in enumerate(("h100_nmse", "h100_p95")):
            ax = axes[row, col]
            for j, (method, label, color) in enumerate(
                (
                    ("maml", "MAML", "#0072B2"),
                    ("pooled96", "Pooled 96", "#999999"),
                    ("pooled164", "Pooled 164", "#D55E00"),
                )
            ):
                values = [
                    next(
                        r
                        for r in summary
                        if r["method"] == method
                        and r["candidate"] == "selected"
                        and int(r["budget"]) == k
                        and r["metric"] == metric
                        and r["group"] == g
                    )
                    for g in ("single", "composition", "ood")
                ]
                ax.bar(
                    np.arange(3) + (j - 1) * 0.24,
                    [r["mean"] for r in values],
                    width=0.23,
                    yerr=[r["sd"] for r in values],
                    capsize=2,
                    label=label,
                    color=color,
                )
            ax.set_xticks(range(3), ["Single", "Combination", "Out of range"])
            ax.set(title=f"K={k}, {'mean' if col == 0 else 'p95'}", ylabel="H100 state NMSE")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.15)
    axes[0, 0].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"fairness_summary.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("validation", "test"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, cells, summary, audit = verify(args.role)
    destination = ARCHIVE / f"{args.role}_analysis"
    destination.mkdir(exist_ok=False)
    if args.role == "test":
        contrasts, worst = comparisons(rows, cells)
        write_csv(destination / "paired_comparisons.csv", contrasts)
        write_csv(destination / "global_worst.csv", worst)
        plot(summary, destination)
    save_json(destination / "audit.json", audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
