"""Audit and summarize the sealed support-context experiment."""

import argparse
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

from adaptive_world_models.config import config_hash
from adaptive_world_models.context_run import verify_seal
from adaptive_world_models.data import file_hash

SPLITS = ("test_single", "test_composition", "test_ood")
TITLES = ("Single-factor shifts", "Unseen combinations", "Out-of-range shifts")
METRICS = ("query_delta_mse", "h1_nmse", "h5_nmse", "h10_nmse", "h20_nmse", "h50_nmse", "h100_nmse")


def grouped(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, content):
    path.write_text(
        json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def summarize(rows):
    result = {k: float(np.mean([float(r[k]) for r in rows])) for k in METRICS}
    errors = np.array([float(r[f"episode_h100_{i}"]) for r in rows for i in range(8)])
    result.update(
        h100_p95=float(np.quantile(errors, 0.95)),
        h100_max=float(errors.max()),
        h100_exceedance_fraction=float(np.mean((errors > 1) | ~np.isfinite(errors))),
        nonfinite_outcomes=int(np.count_nonzero(~np.isfinite(errors))),
    )
    return result


def plot(summary, output, methods, filename, metrics):
    lookup = {(r["method"], r["split"], int(r["budget"]), r["metric"]): r for r in summary}
    fig, axes = plt.subplots(len(metrics), 3, figsize=(13.5, 3.7 * len(metrics) + 1), squeeze=False)
    for j, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for i, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            for method, label in methods:
                entries = [lookup[method, split, k, metric] for k in (20, 100, 200)]
                mean = np.array([r["mean"] for r in entries])
                sd = np.array([r["sd"] for r in entries])
                ax.plot(range(3), mean, marker="o", label=label)
                ax.fill_between(range(3), np.maximum(mean - sd, 1e-9), mean + sd, alpha=0.1)
            ax.set_xticks(range(3), (20, 100, 200))
            ax.set_xlabel("Support transitions")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.suptitle(
        "Sealed independent Cartpole test: support-context comparison\n"
        "Mean +/- three-training-seed SD; three support pools; lower is better"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{filename}.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_context_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(Path("configs/cartpole_context.json").read_text())
    seal = json.loads((args.run / "selection_seal.json").read_text())
    verify_seal(
        seal,
        protocol,
        args.run,
        Path("data/cartpole_context_v1"),
        Path(protocol["source_checkpoints"]),
    )
    metadata = {
        stage: json.loads((args.run / f"{stage}_provenance.json").read_text())
        for stage in ("train", "test")
    }
    for meta in metadata.values():
        assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
        assert config_hash(meta["config"]) == config_hash(protocol)
    with (args.run / "test_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6048
    keys = ("seed", "split", "environment", "pool", "budget", "method")
    assert len(grouped(rows, keys)) == len(rows)
    for row in rows:
        errors = [float(row[f"episode_h100_{i}"]) for i in range(8)]
        assert np.isclose(float(row["h100_nmse"]), np.mean(errors))
    invariant_checks = 0
    for method in ("no_context", "maml_frozen", "pooled_frozen"):
        relevant = [r for r in rows if r["method"] == method]
        for records in grouped(relevant, ("seed", "environment")).values():
            assert len(records) == 9
            for key in ("h10_nmse", "h100_nmse", *(f"episode_h100_{i}" for i in range(8))):
                assert len({r[key] for r in records}) == 1
            invariant_checks += 1
    args.output.mkdir(parents=True)
    seed_rows = []
    for identity, records in grouped(rows, ("seed", "split", "budget", "method")).items():
        seed_rows.append(
            {
                **dict(zip(("seed", "split", "budget", "method"), identity, strict=True)),
                **summarize(records),
            }
        )
    summary = []
    for identity, records in grouped(seed_rows, ("split", "budget", "method")).items():
        assert len(records) == 3
        for metric in (
            *METRICS,
            "h100_p95",
            "h100_max",
            "h100_exceedance_fraction",
            "nonfinite_outcomes",
        ):
            values = [r[metric] for r in records]
            summary.append(
                {
                    **dict(zip(("split", "budget", "method"), identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    **{f"seed_{r['seed']}": r[metric] for r in records},
                }
            )
    pairs = []
    for identity, records in grouped(seed_rows, ("seed", "split", "budget")).items():
        methods = {r["method"]: r for r in records}
        for method in ("context", "no_context", "context_zero", "context_shuffled", "maml"):
            for reference in ("no_context", "finetune", "context"):
                if method == reference:
                    continue
                pairs.append(
                    {
                        **dict(zip(("seed", "split", "budget"), identity, strict=True)),
                        "method": method,
                        "reference": reference,
                        **{
                            f"{m}_relative_change_percent": 100
                            * (methods[method][m] / methods[reference][m] - 1)
                            for m in ("h10_nmse", "h100_nmse", "h100_p95", "h100_max")
                        },
                    }
                )
    pool_rows = []
    fields = ("seed", "split", "budget", "method", "pool")
    for identity, records in grouped(rows, fields).items():
        pool_rows.append({**dict(zip(fields, identity, strict=True)), **summarize(records)})
    write_csv(args.output / "seed_summary.csv", seed_rows)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "paired_seed_comparisons.csv", pairs)
    write_csv(args.output / "support_pool_summary.csv", pool_rows)
    latent_rows = []
    for seed in ("0", "1", "2"):
        valid = [
            r
            for r in rows
            if r["seed"] == seed and r["method"] == "context" and r["budget"] == "100"
        ]
        corrupted = [
            r
            for r in rows
            if r["seed"] == seed and r["method"] == "context_shuffled" and r["budget"] == "100"
        ]
        assert [(r["environment"], r["pool"]) for r in valid] == [
            (r["environment"], r["pool"]) for r in corrupted
        ]
        a = np.array([[float(r["z0"]), float(r["z1"])] for r in valid])
        b = np.array([[float(r["z0"]), float(r["z1"])] for r in corrupted])
        latent_rows.append(
            {
                "seed": seed,
                "budget": 100,
                "task_pool_cases": len(valid),
                "z0_mean": float(a[:, 0].mean()),
                "z1_mean": float(a[:, 1].mean()),
                "z0_sd": float(a[:, 0].std()),
                "z1_sd": float(a[:, 1].std()),
                "centered_context_rms": float(np.sqrt(np.square(a - a.mean(0)).mean())),
                "shuffled_context_change_rms": float(np.sqrt(np.square(a - b).mean())),
            }
        )
    write_csv(args.output / "latent_diagnostics.csv", latent_rows)
    for stage in ("train", "test"):
        save_json(args.output / f"{stage}_provenance.json", metadata[stage])
    save_json(args.output / "test_manifest.json", metadata["test"]["data_manifest"])
    raw = (args.run / "test_metrics.csv").read_bytes()
    (args.output / "test_metrics.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
    diagnostics = {
        "record_count": len(rows),
        "episode_outcomes": len(rows) * 8,
        "support_invariant_task_seed_checks": invariant_checks,
        "training_seconds": metadata["train"]["elapsed_seconds"],
        "test_seconds": metadata["test"]["elapsed_seconds"],
        "training_commit": metadata["train"]["git_commit"],
        "selection_commit_before_test": metadata["test"]["git_commit"],
        "test_metrics_sha256": hashlib.sha256(raw).hexdigest(),
        "nonfinite_record_count": sum(int(r["h100_nonfinite"]) > 0 for r in rows),
        "worst_episode": max(
            (
                {
                    **{k: r[k] for k in keys},
                    "episode": i,
                    "h100_nmse": float(r[f"episode_h100_{i}"]),
                }
                for r in rows
                for i in range(8)
            ),
            key=lambda r: r["h100_nmse"],
        ),
    }
    save_json(args.output / "integrity.json", diagnostics)
    main_methods = (
        ("maml", "MAML"),
        ("finetune", "Fine-tuning"),
        ("context", "Learned context"),
        ("no_context", "No-context training"),
    )
    plot(
        summary,
        args.output,
        main_methods,
        "prediction_comparison",
        (("h10_nmse", "H10 NMSE (40 starts)"), ("h100_nmse", "H100 endpoint NMSE")),
    )
    plot(
        summary,
        args.output,
        main_methods,
        "tail_comparison",
        (("h100_p95", "H100 episode p95"), ("h100_max", "H100 episode maximum")),
    )
    controls = (
        ("context", "Learned context"),
        ("no_context", "No-context training"),
        ("context_zero", "Zero context at test"),
        ("context_shuffled", "Shuffled deltas"),
    )
    plot(summary, args.output, controls, "context_controls", (("h100_nmse", "H100 endpoint NMSE"),))
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )
    print(json.dumps(diagnostics, indent=2))
    for split in SPLITS:
        print(split)
        for method in protocol["methods"]:
            match = [
                r
                for r in summary
                if r["split"] == split
                and r["budget"] == "100"
                and r["method"] == method
                and r["metric"] in ("h10_nmse", "h100_nmse", "h100_p95", "h100_max")
            ]
            print(method, {r["metric"]: [round(r["mean"], 6), round(r["sd"], 6)] for r in match})


if __name__ == "__main__":
    main()
