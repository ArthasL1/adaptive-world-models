"""Audit serialized Reacher arrays independently and prepare course evidence."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.data import file_hash
from adaptive_world_models.evaluation import support_batch
from adaptive_world_models.reacher_revalidation import (
    METRICS,
    checkpoint_lock,
    read_gzip,
    tree_hashes,
)
from adaptive_world_models.replication import write_csv
from adaptive_world_models.revalidation import code_hashes, save_json


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def audit(role, destination):
    import hashlib

    root = Path(f"results/reacher_revalidation_v1/{role}")
    raw = Path(f"outputs/reacher_revalidation_v1/{role}")
    meta = json.loads((root / "provenance.json").read_text())
    p = meta["config"]
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert meta["code_hashes"] == code_hashes()
    assert meta["checkpoint_lock"] == checkpoint_lock(p)
    for name, digest in meta["data_hashes"].items():
        assert file_hash(Path(name)) == digest
    for name, digest in meta["output_hashes"].items():
        assert file_hash(raw / name) == digest
    rows = read_gzip(root / "metrics.csv.gz")
    expected = 7344 if role == "validation" else 2592
    assert len(rows) == expected == meta["records"]
    cells, curves = defaultdict(list), defaultdict(list)
    endpoints, record_map = {}, {}
    for seed in range(3):
        subset = [r for r in rows if r["seed"] == str(seed)]
        with np.load(raw / f"seed_{seed}_traces.npz", allow_pickle=False) as data:
            terms = data["terms"]
        assert terms.shape == (expected // 3, 8, 100, 2) and np.isfinite(terms).all()
        assert np.array_equal(terms[:, :, 0, 0], terms[:, :, 0, 1])
        for row, trace in zip(subset, terms, strict=True):
            values = {
                "teacher_nmse": float(trace[..., 1].mean()),
                "rollout_auc": float(trace[..., 0].mean()),
                **{f"h{h}_nmse": float(trace[:, h - 1, 0].mean()) for h in (1, 10, 50, 100)},
                **{f"episode_h100_{e}": float(trace[e, -1, 0]) for e in range(8)},
            }
            assert all(float(row[k]) == value for k, value in values.items())
            key = tuple(
                row[k] for k in ("seed", "collection", "group", "budget", "method", "candidate")
            )
            cells[key].append(values)
            curves[key].append(trace.mean(0))
            full_key = tuple(
                row[k]
                for k in ("seed", "collection", "environment", "budget", "method", "candidate")
            )
            assert full_key not in record_map
            record_map[full_key] = values
            endpoints[full_key] = trace[:, -1, 0].copy()
    verified_cells = {}
    expected_tasks = 4 if role == "validation" else 8
    for key, items in cells.items():
        assert len(items) == expected_tasks
        errors = [r[f"episode_h100_{e}"] for r in items for e in range(8)]
        verified_cells[key] = {
            **{m: float(np.mean([r[m] for r in items])) for m in METRICS[:6]},
            "h100_p95": float(np.quantile(errors, 0.95)),
            "h100_max": float(max(errors)),
        }
    for row in read(root / "seed_collection_summary.csv"):
        key = tuple(
            row[k] for k in ("seed", "collection", "group", "budget", "method", "candidate")
        )
        assert all(float(row[m]) == verified_cells[key][m] for m in METRICS)
    for row in read(root / "summary.csv"):
        seed_values = []
        for seed in range(3):
            value = np.mean(
                [
                    verified_cells[
                        str(seed),
                        str(c),
                        row["group"],
                        row["budget"],
                        row["method"],
                        row["candidate"],
                    ][row["metric"]]
                    for c in range(3)
                ]
            )
            assert float(row[f"seed_{seed}"]) == value
            seed_values.append(value)
        assert float(row["mean"]) == float(np.mean(seed_values))
        assert float(row["sd"]) == float(np.std(seed_values, ddof=1))
    support_count = 0
    for row in read(root / "support_samples.csv"):
        path = Path(
            f"data/reacher_revalidation_v1/{role}/collection_{row['collection']}/{row['environment']}.npz"
        )
        with np.load(path, allow_pickle=False) as arrays:
            task = {k: torch.from_numpy(arrays[k]) for k in ("states", "actions")}
        batch = support_batch(task, 4, int(row["budget"]), int(row["sample_seed"]))
        digest = hashlib.sha256(b"".join(x.numpy().tobytes() for x in batch)).hexdigest()
        assert digest == row["sha256"]
        support_count += 1
    if role == "test":
        for row in read_gzip(root / "group_curves.csv.gz"):
            key = tuple(
                row[k] for k in ("seed", "collection", "group", "budget", "method", "candidate")
            )
            curve = np.mean(curves[key], axis=0)
            assert float(row["recursive_nmse"]) == float(curve[int(row["step"]) - 1, 0])
            assert float(row["teacher_nmse"]) == float(curve[int(row["step"]) - 1, 1])
        seal = meta["selection_seal"]
        assert seal == json.loads(Path(p["validation_archive"], "selection_seal.json").read_text())
        for key, value in record_map.items():
            if key[-1] == "selected":
                choice = seal["choices"][f"{key[-2]}_k{key[3]}"]["candidate"]
                if choice in ("zero", "lr0.1_s20"):
                    alias = "frozen" if choice == "zero" else "legacy"
                    assert value == record_map[(*key[:-1], alias)]
        comparisons = []
        for group in ("single", "composition", "ood"):
            for budget in ("20", "100"):
                for method in ("maml", "finetune"):
                    for reference_method, reference_variant in (
                        (method, "frozen"),
                        (method, "legacy"),
                        ("finetune", "selected"),
                        ("finetune", "frozen"),
                    ):
                        for metric in ("teacher_nmse", "h100_nmse", "h100_p95", "h100_max"):
                            selected = np.array(
                                [
                                    [
                                        verified_cells[
                                            str(s), str(c), group, budget, method, "selected"
                                        ][metric]
                                        for c in range(3)
                                    ]
                                    for s in range(3)
                                ]
                            )
                            reference = np.array(
                                [
                                    [
                                        verified_cells[
                                            str(s),
                                            str(c),
                                            group,
                                            budget,
                                            reference_method,
                                            reference_variant,
                                        ][metric]
                                        for c in range(3)
                                    ]
                                    for s in range(3)
                                ]
                            )
                            comparisons.append(
                                {
                                    "group": group,
                                    "budget": budget,
                                    "method": method,
                                    "reference_method": reference_method,
                                    "reference_variant": reference_variant,
                                    "metric": metric,
                                    "selected_mean": float(selected.mean()),
                                    "reference_mean": float(reference.mean()),
                                    "change_percent": float(
                                        100 * (selected.mean() / reference.mean() - 1)
                                    ),
                                    "better_seeds_of_3": int(
                                        (selected.mean(1) < reference.mean(1)).sum()
                                    ),
                                    "better_collections_of_3": int(
                                        (selected.mean(0) < reference.mean(0)).sum()
                                    ),
                                    "better_cells_of_9": int((selected < reference).sum()),
                                }
                            )
        write_csv(destination / "paired_comparisons.csv", comparisons)
        global_max = []
        for group in ("single", "composition", "ood"):
            for budget in ("20", "100"):
                for method in ("maml", "finetune"):
                    for variant in ("frozen", "legacy", "selected"):
                        values = [
                            v
                            for k, v in endpoints.items()
                            if k[3:] == (budget, method, variant)
                            and next(t["group"] for t in p["test_tasks"] if t["id"] == k[2])
                            == group
                        ]
                        global_max.append(
                            {
                                "group": group,
                                "budget": budget,
                                "method": method,
                                "candidate": variant,
                                "global_episode_max": float(np.max(values)),
                            }
                        )
        write_csv(destination / "global_episode_maxima.csv", global_max)
    result = {
        "role": role,
        "records_checked": expected,
        "episode_step_records_checked": expected * 8 * 100,
        "support_hashes_recomputed": support_count,
        "summary_rows_recomputed": len(read(root / "summary.csv")),
        "source_lock_verified": True,
        "archive_hashes": tree_hashes(root),
    }
    save_json(destination / f"{role}_audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "archive_hashes"}))


def plots(destination):
    root = Path("results/reacher_revalidation_v1/test")
    lookup = {
        (r["group"], r["budget"], r["method"], r["candidate"], r["metric"]): r
        for r in read(root / "summary.csv")
    }
    methods = [
        ("maml", "frozen"),
        ("maml", "legacy"),
        ("maml", "selected"),
        ("finetune", "frozen"),
        ("finetune", "legacy"),
        ("finetune", "selected"),
    ]
    labels = [
        "MAML frozen",
        "MAML legacy",
        "MAML selected",
        "Pooled frozen",
        "FT legacy",
        "FT selected",
    ]
    colors = ["#bdd5ea", "#7daed1", "#2166ac", "#fbd6b8", "#f7a45c", "#c35400"]
    for budget in ("20", "100"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for col, group in enumerate(("single", "composition", "ood")):
            for row, metric in enumerate(("h100_nmse", "h100_p95")):
                values = [lookup[group, budget, m, c, metric] for m, c in methods]
                axes[row, col].bar(
                    range(6),
                    [float(v["mean"]) for v in values],
                    yerr=[float(v["sd"]) for v in values],
                    color=colors,
                    capsize=3,
                )
                axes[row, col].set_title(group if row == 0 else "")
                axes[row, col].set_xticks(
                    range(6), ["M0", "M old", "M sel", "P0", "FT old", "FT sel"], rotation=30
                )
                axes[row, col].set_ylabel("H100 NMSE" if row == 0 else "H100 episode p95")
                axes[row, col].grid(axis="y", alpha=0.2)
        fig.suptitle(
            f"Reacher independent test, K={budget}: fixed pilot-trained models\nMean +/- training-seed SD; three independent collections averaged per seed"
        )
        fig.legend(
            [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors],
            labels,
            loc="lower center",
            ncol=3,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.09, 1, 0.94))
        for ext in ("png", "pdf"):
            fig.savefig(destination / f"test_k{budget}.{ext}", dpi=180)
        plt.close(fig)
    curves = read_gzip(root / "group_curves.csv.gz")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for row, budget in enumerate(("20", "100")):
        for col, group in enumerate(("single", "composition", "ood")):
            for (method, variant), label, color in zip(methods, labels, colors, strict=True):
                subset = [
                    r
                    for r in curves
                    if (r["group"], r["budget"], r["method"], r["candidate"])
                    == (group, budget, method, variant)
                ]
                values = [
                    np.mean([float(r["recursive_nmse"]) for r in subset if r["step"] == str(h)])
                    for h in range(1, 101)
                ]
                axes[row, col].plot(
                    range(1, 101),
                    values,
                    label=label,
                    color=color,
                    linestyle={"frozen": ":", "legacy": "--", "selected": "-"}[variant],
                )
            axes[row, col].set_title(f"{group}, K={budget}")
            axes[row, col].set_xlabel("Open-loop prediction step")
            axes[row, col].set_ylabel("State NMSE")
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        "Reacher independent test: error accumulation\nMeans over tasks, query episodes, collections, and trained seeds"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"test_curves.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    destination = Path("results/reacher_revalidation_v1/analysis")
    destination.mkdir(parents=True, exist_ok=True)
    audit(args.role, destination)
    if args.role == "test":
        plots(destination)


if __name__ == "__main__":
    main()
