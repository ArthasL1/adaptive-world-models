"""Independently verify Reacher budget outputs, paired contrasts, and learning curves."""

import argparse
import csv
import hashlib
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
from adaptive_world_models.reacher_budget import ARCHIVE, ROOT, historical_lock
from adaptive_world_models.reacher_revalidation import METRICS, read_gzip, tree_hashes, write_gzip
from adaptive_world_models.replication import write_csv
from adaptive_world_models.revalidation import code_hashes, save_json
from adaptive_world_models.training import state_hash

FIELDS = ("arm", "seed", "collection", "group", "budget", "method", "candidate")


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_training(meta):
    for seed in range(3):
        root = ROOT / "training" / f"seed_{seed}"
        for method in ("maml", "pretrained"):
            record = meta["training"][str(seed)]["metadata"][method]
            old = torch.load(
                Path(f"outputs/reacher_pilot_v1/seed_{seed}/{method}.pt"), weights_only=True
            )
            selected = torch.load(root / f"{method}.pt", weights_only=True)
            final = torch.load(root / f"{method}_resume_final.pt", weights_only=True)
            prefix = torch.load(root / f"{method}_resume_300.pt", weights_only=True)
            assert record["source_transition_draws"] == 984000
            assert state_hash(prefix["model"]) == old["final_state_sha256"]
            assert state_hash(final["model"]) == record["final_state_sha256"]
            assert state_hash(selected["state_dict"]) == record["selected_state_sha256"]
            for checkpoint, steps in ((prefix, 300), (final, 1500)):
                assert all(
                    int(state["step"]) == steps
                    for state in checkpoint["optimizer"]["state"].values()
                )
            for key in ("state_mean", "state_std", "delta_mean", "delta_std"):
                assert torch.equal(selected["state_dict"][key], old["state_dict"][key])
            logs = [
                json.loads(line)
                for line in (root / f"{method}_training.jsonl").read_text().splitlines()
            ]
            assert [r["iteration"] for r in logs] == list(range(50, 1501, 50))
            best = min(logs, key=lambda r: r["validation_post_adaptation_nmse"])
            assert best["iteration"] == selected["best_iteration"]
            assert best["validation_post_adaptation_nmse"] == selected["validation_score"]
            old_logs = [
                json.loads(line)
                for line in Path(f"outputs/reacher_pilot_v1/seed_{seed}/{method}_training.jsonl")
                .read_text()
                .splitlines()
            ]
            assert len(old_logs) == 6
            for a, b in zip(logs[:6], old_logs, strict=True):
                assert all(
                    a[k] == b[k] for k in ("iteration", "loss", "validation_post_adaptation_nmse")
                )


def audit(stage, destination):
    root = ARCHIVE / stage
    meta = json.loads((root / "provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["git_dirty"] and not meta.get("smoke", False)
    assert meta["code_hashes"] == code_hashes()
    lock = historical_lock(meta["config"])
    training_meta = (
        meta
        if stage == "validation"
        else json.loads((ARCHIVE / "validation/provenance.json").read_text())
    )
    assert training_meta["historical_lock"] == lock
    for name, digest in training_meta["training_hashes"].items():
        assert file_hash(ROOT / "training" / name) == digest
    verify_training(training_meta)
    for name, digest in meta["output_hashes"].items():
        assert file_hash(ROOT / stage / name) == digest
    if stage == "test":
        for name, digest in meta["data_hashes"].items():
            assert file_hash(Path("data/reacher_budget_v1/test") / name) == digest
    rows = read_gzip(root / "metrics.csv.gz")
    expected = 14688 if stage == "validation" else 6912
    assert len(rows) == expected == meta["records"]
    cells, curves, episodes = defaultdict(list), defaultdict(list), defaultdict(list)
    record_lookup = {}
    for arm in ("updates300", "updates1500"):
        for seed in range(3):
            subset = [r for r in rows if r["arm"] == arm and r["seed"] == str(seed)]
            path = (
                Path("outputs/reacher_revalidation_v1/validation") / f"seed_{seed}_traces.npz"
                if arm == "updates300" and stage == "validation"
                else ROOT / stage / f"{arm}_seed_{seed}_traces.npz"
            )
            with np.load(path, allow_pickle=False) as data:
                terms = data["terms"]
            assert terms.shape == (expected // 6, 8, 100, 2) and np.isfinite(terms).all()
            assert np.array_equal(terms[:, :, 0, 0], terms[:, :, 0, 1])
            for row, trace in zip(subset, terms, strict=True):
                values = {
                    "teacher_nmse": float(trace[..., 1].mean()),
                    "rollout_auc": float(trace[..., 0].mean()),
                    **{f"h{h}_nmse": float(trace[:, h - 1, 0].mean()) for h in (1, 10, 50, 100)},
                    **{f"episode_h100_{e}": float(trace[e, -1, 0]) for e in range(8)},
                }
                assert all(float(row[k]) == v for k, v in values.items())
                key = tuple(row[k] for k in FIELDS)
                cells[key].append(values)
                curves[key].append(trace.mean(0))
                episodes[arm, row["group"], row["budget"], row["method"], row["candidate"]].extend(
                    trace[:, -1, 0].tolist()
                )
                record_key = tuple(
                    row[k]
                    for k in (
                        "arm",
                        "seed",
                        "collection",
                        "environment",
                        "budget",
                        "method",
                        "candidate",
                    )
                )
                assert record_key not in record_lookup
                record_lookup[record_key] = values
    verified = {}
    for key, items in cells.items():
        assert len(items) == (4 if stage == "validation" else 8)
        endpoints = [r[f"episode_h100_{e}"] for r in items for e in range(8)]
        verified[key] = {
            **{m: float(np.mean([r[m] for r in items])) for m in METRICS[:6]},
            "h100_p95": float(np.quantile(endpoints, 0.95)),
            "h100_max": float(max(endpoints)),
        }
    for row in read(root / "seed_collection_summary.csv"):
        key = tuple(row[k] for k in FIELDS)
        assert all(float(row[m]) == verified[key][m] for m in METRICS)
    for row in read(root / "summary.csv"):
        values = []
        for seed in range(3):
            value = float(
                np.mean(
                    [
                        verified[
                            row["arm"],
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
            )
            assert value == float(row[f"seed_{seed}"])
            values.append(value)
        assert float(row["mean"]) == float(np.mean(values))
        assert float(row["sd"]) == float(np.std(values, ddof=1))
    data_root = (
        Path("data/reacher_revalidation_v1/validation")
        if stage == "validation"
        else Path("data/reacher_budget_v1/test")
    )
    matched = defaultdict(set)
    for row in read(root / "support_samples.csv"):
        with np.load(
            data_root / f"collection_{row['collection']}" / f"{row['environment']}.npz",
            allow_pickle=False,
        ) as arrays:
            task = {k: torch.from_numpy(arrays[k]) for k in ("states", "actions")}
        batch = support_batch(task, 4, int(row["budget"]), int(row["sample_seed"]))
        digest = hashlib.sha256(b"".join(x.numpy().tobytes() for x in batch)).hexdigest()
        assert digest == row["sha256"]
        matched[row["collection"], row["environment"], row["budget"]].add(digest)
    assert all(len(v) == 1 for v in matched.values())
    if stage == "test":
        choices = meta["selection_seal"]["choices"]
        assert meta["selection_seal"] == json.loads(
            (ARCHIVE / "validation/selection_seal.json").read_text()
        )
        for key, values in record_lookup.items():
            if key[-1] == "fixed300" and key[0] == "updates300":
                assert values == record_lookup[(*key[:-1], "selected")]
            if key[-1] == "selected":
                chosen = choices[key[0]][f"{key[-2]}_k{key[4]}"]["candidate"]
                if chosen in ("zero", "lr0.1_s20"):
                    alias = "frozen" if chosen == "zero" else "legacy"
                    assert values == record_lookup[(*key[:-1], alias)]
        contrasts = []
        for group in ("single", "composition", "ood"):
            for k in ("20", "100"):
                for method in ("maml", "finetune"):
                    definitions = [
                        (
                            "budget_selected",
                            "updates1500",
                            method,
                            "selected",
                            "updates300",
                            method,
                            "selected",
                        ),
                        (
                            "budget_fixed300",
                            "updates1500",
                            method,
                            "fixed300",
                            "updates300",
                            method,
                            "selected",
                        ),
                        (
                            "retuning1500",
                            "updates1500",
                            method,
                            "selected",
                            "updates1500",
                            method,
                            "fixed300",
                        ),
                        (
                            "budget_frozen",
                            "updates1500",
                            method,
                            "frozen",
                            "updates300",
                            method,
                            "frozen",
                        ),
                        (
                            "budget_legacy",
                            "updates1500",
                            method,
                            "legacy",
                            "updates300",
                            method,
                            "legacy",
                        ),
                        (
                            "adaptation1500",
                            "updates1500",
                            method,
                            "selected",
                            "updates1500",
                            method,
                            "frozen",
                        ),
                    ]
                    if method == "maml":
                        definitions += [
                            (
                                f"maml_vs_finetune_{arm}",
                                arm,
                                "maml",
                                "selected",
                                arm,
                                "finetune",
                                "selected",
                            )
                            for arm in ("updates300", "updates1500")
                        ]
                    for label, arm_a, method_a, var_a, arm_b, method_b, var_b in definitions:
                        for metric in METRICS:
                            a = np.array(
                                [
                                    [
                                        verified[arm_a, str(s), str(c), group, k, method_a, var_a][
                                            metric
                                        ]
                                        for c in range(3)
                                    ]
                                    for s in range(3)
                                ]
                            )
                            b = np.array(
                                [
                                    [
                                        verified[arm_b, str(s), str(c), group, k, method_b, var_b][
                                            metric
                                        ]
                                        for c in range(3)
                                    ]
                                    for s in range(3)
                                ]
                            )
                            contrasts.append(
                                {
                                    "group": group,
                                    "budget": k,
                                    "method": method,
                                    "contrast": label,
                                    "metric": metric,
                                    "value_a": float(a.mean()),
                                    "value_b": float(b.mean()),
                                    "change_percent": float(100 * (a.mean() / b.mean() - 1)),
                                    "better_seeds_of_3": int((a.mean(1) < b.mean(1)).sum()),
                                    "better_collections_of_3": int((a.mean(0) < b.mean(0)).sum()),
                                    "better_cells_of_9": int((a < b).sum()),
                                    **{
                                        f"seed_{i}_change_percent": float(
                                            100 * (a[i].mean() / b[i].mean() - 1)
                                        )
                                        for i in range(3)
                                    },
                                }
                            )
        write_csv(destination / "paired_comparisons.csv", contrasts)
        write_csv(
            destination / "global_episode_maxima.csv",
            [
                {
                    **dict(
                        zip(("arm", "group", "budget", "method", "candidate"), key, strict=True)
                    ),
                    "global_episode_max": max(values),
                }
                for key, values in episodes.items()
            ],
        )
        curve_rows = []
        for key, items in curves.items():
            values = np.mean(items, axis=0)
            for h in range(100):
                curve_rows.append(
                    {
                        **dict(zip(FIELDS, key, strict=True)),
                        "step": h + 1,
                        "recursive_nmse": float(values[h, 0]),
                        "teacher_nmse": float(values[h, 1]),
                    }
                )
        write_gzip(destination / "test_group_curves.csv.gz", curve_rows)
    save_json(
        destination / f"{stage}_audit.json",
        {
            "records": len(rows),
            "episode_step_records": expected * 8 * 100,
            "summary_rows": len(read(root / "summary.csv")),
            "support_hashes": len(read(root / "support_samples.csv")),
            "exact_training_prefixes": 6,
            "optimizer_steps_verified": [300, 1500],
            "nonfinite_entries": 0,
            "code_hashes": code_hashes(),
            "archive_hashes": tree_hashes(root),
        },
    )
    print(
        json.dumps(
            {"stage": stage, "records": len(rows), "all_raw_traces_and_summaries_verified": True}
        )
    )


def training_plot(destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for axis, method in zip(axes, ("maml", "pretrained"), strict=True):
        for seed in range(3):
            rows = [
                json.loads(line)
                for line in (ROOT / f"training/seed_{seed}/{method}_training.jsonl")
                .read_text()
                .splitlines()
            ]
            axis.plot(
                [r["iteration"] for r in rows],
                [r["validation_post_adaptation_nmse"] for r in rows],
                label=f"Seed {seed}",
            )
            best = min(rows, key=lambda r: r["validation_post_adaptation_nmse"])
            axis.scatter(
                best["iteration"],
                best["validation_post_adaptation_nmse"],
                s=45,
                edgecolors="black",
                zorder=5,
            )
        axis.axvline(300, color="black", linestyle=":", label="Old budget")
        axis.set(
            title="MAML" if method == "maml" else "Pooled pretraining",
            xlabel="Source optimizer updates",
            ylabel="Checkpoint-validation H100 NMSE",
        )
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(
        "Reacher training budget: identical 300-update prefixes\nOriginal checkpoint selector retained: K=20, rate=0.1, 20 adaptation steps"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"training_curves.{ext}", dpi=180)
    plt.close(fig)


def test_plots(destination):
    rows = read(ARCHIVE / "test/summary.csv")
    lookup = {
        (r["arm"], r["group"], r["budget"], r["method"], r["candidate"], r["metric"]): r
        for r in rows
    }
    colors = ["#84b6d9", "#2166ac", "#f4b87f", "#c35400"]
    arms = [
        ("updates300", "maml"),
        ("updates1500", "maml"),
        ("updates300", "finetune"),
        ("updates1500", "finetune"),
    ]
    labels = ["MAML 300", "MAML 1500", "FT 300", "FT 1500"]
    for k in ("20", "100"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for col, g in enumerate(("single", "composition", "ood")):
            for row, m in enumerate(("h100_nmse", "h100_p95")):
                values = [lookup[a, g, k, method, "selected", m] for a, method in arms]
                axes[row, col].bar(
                    range(4),
                    [float(r["mean"]) for r in values],
                    yerr=[float(r["sd"]) for r in values],
                    capsize=3,
                    color=colors,
                )
                axes[row, col].set_xticks(range(4), labels, rotation=22, ha="right")
                axes[row, col].set_title(g if row == 0 else "")
                axes[row, col].set_ylabel("H100 mean NMSE" if row == 0 else "H100 episode p95")
                axes[row, col].grid(axis="y", alpha=0.2)
        fig.suptitle(
            f"Reacher independent test, K={k}: 300 vs 1500 source updates\nValidation-selected adaptation; mean +/- training-seed SD after averaging collections"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        for ext in ("png", "pdf"):
            fig.savefig(destination / f"budget_k{k}.{ext}", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    args = parser.parse_args()
    destination = ARCHIVE / "analysis"
    destination.mkdir(exist_ok=True, parents=True)
    audit(args.stage, destination)
    if args.stage == "validation":
        training_plot(destination)
    else:
        test_plots(destination)


if __name__ == "__main__":
    main()
