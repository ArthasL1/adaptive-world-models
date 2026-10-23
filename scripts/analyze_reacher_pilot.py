"""Verify and archive the validation-only Reacher pipeline pilot."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.data import file_hash, fit_normalization
from adaptive_world_models.replication import checkpoint_lock, write_csv
from adaptive_world_models.revalidation import code_hashes, save_json

METRICS = (
    "teacher_nmse",
    "h1_nmse",
    "h10_nmse",
    "h50_nmse",
    "h100_nmse",
    "rollout_auc",
    "h100_p95",
    "h100_max",
)


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def mean_rows(rows, fields):
    return [
        {
            **dict(zip(fields, key, strict=True)),
            **{m: float(np.mean([r[m] for r in items])) for m in METRICS},
        }
        for key, items in group(rows, fields).items()
    ]


def compress(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))


def plot(summary, output):
    lookup = {(r["group"], r["budget"], r["method"], r["metric"]): r for r in summary}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    methods = ("maml_frozen", "maml", "pooled_frozen", "finetune")
    labels = ("MAML frozen", "MAML adapted", "Pooled frozen", "Fine-tuned")
    for i, budget in enumerate(("20", "100")):
        for j, kind in enumerate(("single", "composition", "ood")):
            ax = axes[i, j]
            values = [lookup[kind, budget, method, "h100_nmse"] for method in methods]
            ax.bar(range(4), [r["mean"] for r in values], yerr=[r["sd"] for r in values], capsize=3)
            ax.set_xticks(range(4), labels, rotation=20, ha="right")
            ax.set_title(f"{kind}, K={budget}")
            ax.set_ylabel("H100 state NMSE")
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Reacher pilot: validation only, 300 training updates\nMean +/- training-seed SD after averaging three collections; no final test"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"validation_h100.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/reacher_pilot_v1"))
    parser.add_argument("--data", type=Path, default=Path("data/reacher_pilot_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run / "provenance.json").read_text())
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert meta["code_hashes"] == code_hashes()
    assert meta["cartpole_checkpoint_lock"] == checkpoint_lock(
        json.loads(Path("configs/cartpole_conservative.json").read_text())
    )
    for name, digest in meta["output_hashes"].items():
        assert file_hash(args.run / name) == digest
    for name, digest in meta["data_hashes"].items():
        assert file_hash(args.data / name) == digest
    source_tasks = []
    for entry in meta["manifests"][0]["files"]:
        with np.load(args.data / "source" / entry["path"], allow_pickle=False) as arrays:
            source_tasks.append(
                {
                    "states": torch.from_numpy(arrays["states"]),
                    "actions": torch.from_numpy(arrays["actions"]),
                }
            )
    normalization = fit_normalization(source_tasks)
    args.output.mkdir(parents=True, exist_ok=False)
    all_rows, checkpoint_metadata, support_records = [], {}, []
    for seed in range(3):
        rows = read(args.run / f"seed_{seed}_metrics.csv")
        with np.load(args.run / f"seed_{seed}_traces.npz", allow_pickle=False) as data:
            values = data["terms"]
        assert values.shape == (144, 8, 100, 2) and np.isfinite(values).all()
        for i, row in enumerate(rows):
            assert float(values[i, :, -1, 0].mean()) == float(row["h100_nmse"])
            assert float(values[i, :, :, 1].mean()) == float(row["teacher_nmse"])
            assert float(values[i, :, :, 0].mean()) == float(row["rollout_auc"])
            assert all(
                float(values[i, e, -1, 0]) == float(row[f"episode_h100_{e}"]) for e in range(8)
            )
        all_rows.extend(rows)
        support_records.extend(read(args.run / f"seed_{seed}_supports.csv"))
        compress(
            args.output / f"seed_{seed}_curves.csv.gz", read(args.run / f"seed_{seed}_curves.csv")
        )
        checkpoint_metadata[str(seed)] = {}
        for method in ("maml", "pretrained", "random_init"):
            checkpoint = torch.load(args.run / f"seed_{seed}" / f"{method}.pt", weights_only=True)
            assert all(
                torch.equal(value, checkpoint["state_dict"][key])
                for key, value in normalization.items()
            )
            checkpoint_metadata[str(seed)][method] = {
                k: v for k, v in checkpoint.items() if k != "state_dict"
            }
            if method != "random_init":
                log = args.run / f"seed_{seed}" / f"{method}_training.jsonl"
                (args.output / f"seed_{seed}_{method}_training.jsonl").write_bytes(
                    log.read_bytes().replace(b"\r\n", b"\n")
                )
                assert checkpoint["source_transition_draws"] == 300 * 4 * 164
    assert all_rows == read(args.run / "metrics.csv") and len(all_rows) == 432
    for items in group(support_records, ("collection", "environment", "budget")).values():
        assert len(items) == 3 and len({r["sha256"] for r in items}) == 1
    for items in group(
        [r for r in all_rows if r["method"].endswith("frozen")],
        ("seed", "collection", "environment", "method"),
    ).values():
        assert len(items) == 2
        assert all(items[0][k] == items[1][k] for k in METRICS[:6])
    cells = []
    fields = ("seed", "collection", "group", "budget", "method")
    for key, items in group(all_rows, fields).items():
        assert len(items) == 2
        errors = np.array([float(r[f"episode_h100_{e}"]) for r in items for e in range(8)])
        cells.append(
            {
                **dict(zip(fields, key, strict=True)),
                **{m: float(np.mean([float(r[m]) for r in items])) for m in METRICS[:6]},
                "h100_p95": float(np.quantile(errors, 0.95)),
                "h100_max": float(errors.max()),
            }
        )
    seed_rows = mean_rows(cells, ("seed", "group", "budget", "method"))
    summary = []
    for identity, items in group(seed_rows, ("group", "budget", "method")).items():
        assert len(items) == 3
        for metric in METRICS:
            values = [r[metric] for r in items]
            summary.append(
                {
                    **dict(zip(("group", "budget", "method"), identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    **{f"seed_{r['seed']}": r[metric] for r in items},
                }
            )
    for name, rows in (
        ("metrics.csv", all_rows),
        ("support_samples.csv", support_records),
        ("seed_collection_summary.csv", cells),
        ("seed_summary.csv", seed_rows),
        ("summary.csv", summary),
    ):
        write_csv(args.output / name, rows)
    save_json(args.output / "checkpoint_metadata.json", checkpoint_metadata)
    save_json(args.output / "normalization.json", {k: v.tolist() for k, v in normalization.items()})
    (args.output / "provenance.json").write_bytes(
        (args.run / "provenance.json").read_bytes().replace(b"\r\n", b"\n")
    )
    save_json(args.output / "protocol.json", meta["config"])
    save_json(
        args.output / "integrity.json",
        {
            "records": 432,
            "episode_step_predictions": 345600,
            "nonfinite_entries": 0,
            "matched_support_sets": 36,
            "frozen_invariance_groups": 108,
            "all_checkpoint_normalization_matches_source_only": True,
            "elapsed_seconds": meta["elapsed_seconds"],
            "interpretation": meta["interpretation"],
        },
    )
    plot(summary, args.output)
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )
    print(json.dumps({"records": len(all_rows), "elapsed_seconds": meta["elapsed_seconds"]}))
    for row in summary:
        if row["metric"] == "h100_nmse":
            print(
                row["group"],
                row["budget"],
                row["method"],
                round(row["mean"], 5),
                round(row["sd"], 5),
            )


if __name__ == "__main__":
    main()
