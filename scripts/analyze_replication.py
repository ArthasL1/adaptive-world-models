"""Analyze frozen-model replication without changing selections or checkpoints."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.data import file_hash
from adaptive_world_models.replication import checkpoint_lock, write_csv
from adaptive_world_models.revalidation import code_hashes, save_json

CONDITIONS = ("tasks9", "tasks17", "tasks25")
SPLITS = ("test_single", "test_composition", "test_ood")
METHODS = ("maml", "finetune", "maml_frozen", "pooled_frozen")
MAIN_METRICS = (
    "teacher_state_nmse",
    "teacher_delta_mse",
    "h1_nmse",
    "h10_nmse",
    "h50_nmse",
    "h100_nmse",
    "h100_p95",
    "h100_max",
    "rollout_auc",
    "h100_exceedance_fraction",
    "end_teacher_forced",
    "end_propagated_input",
    "end_cross_term",
    "end_circle_defect",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def grouped(rows, fields):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    return result


def summarize(rows):
    result = {k: float(np.mean([float(r[k]) for r in rows])) for k in MAIN_METRICS}
    errors = np.array([float(r[f"episode_h100_{i}"]) for r in rows for i in range(8)])
    result.update(
        h100_p95=float(np.quantile(errors, 0.95)),
        h100_max=float(errors.max()),
        h100_exceedance_fraction=float(np.mean(errors > 1)),
    )
    return result


def summarize_groups(rows, fields):
    return [
        {**dict(zip(fields, identity, strict=True)), **summarize(items)}
        for identity, items in grouped(rows, fields).items()
    ]


def average_groups(rows, fields):
    return [
        {
            **dict(zip(fields, identity, strict=True)),
            **{m: float(np.mean([float(r[m]) for r in items])) for m in MAIN_METRICS},
        }
        for identity, items in grouped(rows, fields).items()
    ]


def mean_sd_rows(rows, fields, replicate):
    output = []
    for identity, items in grouped(rows, fields).items():
        assert len(items) == 3
        for metric in MAIN_METRICS:
            values = [float(r[metric]) for r in items]
            output.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    **{f"{replicate}_{r[replicate]}": float(r[metric]) for r in items},
                }
            )
    return output


def comparisons(cells):
    lookup = {
        (
            r["condition"],
            r["seed"],
            r["support_collection"],
            r["split"],
            r["budget"],
            r["method"],
        ): r
        for r in cells
    }
    rows = []
    for condition in CONDITIONS:
        for seed in ("0", "1", "2"):
            for collection in ("0", "1", "2"):
                for split in SPLITS:
                    for budget in ("20", "100"):
                        pairs = [
                            ("maml_vs_finetune", condition, "maml", condition, "finetune"),
                            ("maml_adaptation", condition, "maml", condition, "maml_frozen"),
                            (
                                "pooled_adaptation",
                                condition,
                                "finetune",
                                condition,
                                "pooled_frozen",
                            ),
                        ]
                        if condition != "tasks9":
                            pairs.extend(
                                [
                                    ("maml_vs_tasks9", condition, "maml", "tasks9", "maml"),
                                    (
                                        "finetune_vs_tasks9",
                                        condition,
                                        "finetune",
                                        "tasks9",
                                        "finetune",
                                    ),
                                ]
                            )
                        for contrast, a, ma, b, mb in pairs:
                            treated, reference = (
                                lookup[a, seed, collection, split, budget, ma],
                                lookup[b, seed, collection, split, budget, mb],
                            )
                            for metric in MAIN_METRICS:
                                x, y = float(treated[metric]), float(reference[metric])
                                rows.append(
                                    {
                                        "condition": condition,
                                        "seed": seed,
                                        "collection": collection,
                                        "split": split,
                                        "budget": budget,
                                        "contrast": contrast,
                                        "metric": metric,
                                        "treated": x,
                                        "reference": y,
                                        "difference": x - y,
                                        "relative_change_percent": 100 * (x / y - 1)
                                        if y != 0
                                        else "",
                                    }
                                )
    return rows


def tradeoffs(primary):
    fields = ("condition", "seed", "environment", "split", "budget", "support_collection")
    rows = []
    for identity, items in grouped(primary, fields).items():
        methods = {r["method"]: r for r in items}
        for method, frozen in (("maml", "maml_frozen"), ("finetune", "pooled_frozen")):
            a, b = methods[method], methods[frozen]
            local = float(a["teacher_state_nmse"]) - float(b["teacher_state_nmse"])
            rollout = float(a["h100_nmse"]) - float(b["h100_nmse"])
            label = (
                ("teacher_better" if local < 0 else "teacher_worse_or_equal")
                + "__"
                + ("rollout_better" if rollout < 0 else "rollout_worse_or_equal")
            )
            rows.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "method": method,
                    "teacher_difference": local,
                    "h100_difference": rollout,
                    "category": label,
                    "teacher_before": float(b["teacher_state_nmse"]),
                    "teacher_after": float(a["teacher_state_nmse"]),
                    "h100_before": float(b["h100_nmse"]),
                    "h100_after": float(a["h100_nmse"]),
                }
            )
    return rows


def sensitivities(rows):
    fields = ("condition", "seed", "environment", "split", "budget", "method")
    results = []
    for identity, items in grouped(rows, fields).items():
        assert len(items) == 9
        for metric in ("teacher_state_nmse", "h100_nmse", "rollout_auc"):
            matrix = np.empty((3, 3))
            for r in items:
                matrix[int(r["support_collection"]), int(r["query_collection"])] = float(r[metric])
            mean = matrix.mean()
            a = matrix.mean(1) - mean
            b = matrix.mean(0) - mean
            interaction = matrix - mean - a[:, None] - b[None, :]
            total = float(np.mean((matrix - mean) ** 2))
            support = float(np.mean(a * a))
            query = float(np.mean(b * b))
            joint = float(np.mean(interaction**2))
            assert np.isclose(total, support + query + joint, rtol=1e-10, atol=1e-20)
            if identity[-1].endswith("_frozen"):
                assert support < 1e-20 and joint < 1e-20
            results.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "mean": float(mean),
                    "total_mean_square": total,
                    "support_mean_square": support,
                    "query_mean_square": query,
                    "interaction_mean_square": joint,
                }
            )
    return results


def figures(summary, collection_summary, curves, output):
    metrics = (
        ("h100_nmse", "H100 mean"),
        ("h100_p95", "Episode p95"),
        ("h100_max", "Episode maximum"),
    )
    lookup = {
        (
            r["condition"],
            r["support_collection"],
            r["method"],
            r["split"],
            r["budget"],
            r["metric"],
        ): r
        for r in collection_summary
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for collection in ("0", "1", "2"):
            values = [lookup[c, collection, "maml", "test_ood", "20", metric] for c in CONDITIONS]
            ax.errorbar(
                range(3),
                [r["mean"] for r in values],
                yerr=[r["sd"] for r in values],
                marker="o",
                capsize=3,
                label=f"Collection {int(collection) + 1}",
            )
        ax.set_xticks(range(3), ("9 tasks", "17 tasks", "25 tasks"))
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Frozen MAML checkpoints: out-of-range shifts, K=20\nEach line uses an independent support/query collection; bars = training-seed SD"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"collection_replication.{ext}", dpi=180)
    plt.close(fig)
    selected = [r for r in curves if r["split"] == "test_ood" and r["budget"] == "20"]
    groups = grouped(selected, ("condition", "method", "step"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey="row")
    names = {
        "maml": "Adapted MAML",
        "finetune": "Ordinary fine-tuning",
        "maml_frozen": "Frozen MAML",
        "pooled_frozen": "Frozen pooled",
    }
    for col, condition in enumerate(CONDITIONS):
        for row, (metric, label) in enumerate(
            (("teacher_forced", "True-state one-step NMSE"), ("rollout", "Recursive endpoint NMSE"))
        ):
            ax = axes[row, col]
            for method in METHODS:
                values = [
                    np.mean([float(r[metric]) for r in groups[condition, method, str(h)]])
                    for h in range(1, 101)
                ]
                ax.plot(
                    range(1, 101),
                    values,
                    label=names[method],
                    linestyle="--" if method.endswith("_frozen") else "-",
                )
            ax.set_yscale("log")
            ax.set_ylabel(label)
            ax.set_xlabel("Query time step")
            ax.set_title(condition[5:] + " source tasks")
            ax.grid(alpha=0.2)
    fig.suptitle(
        "Out-of-range K=20: true-state accuracy versus recursive prediction\nEqual-weight mean over three trained seeds and three independent paired collections"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"error_accumulation.{ext}", dpi=180)
    plt.close(fig)


def compress_rows(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_replication_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run / "provenance.json").read_text())
    protocol = meta["config"]
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert (
        checkpoint_lock(protocol) == meta["checkpoint_lock"]
        and code_hashes() == meta["code_hashes"]
    )
    for name, digest in meta["output_hashes"].items():
        assert file_hash(args.run / name) == digest, name
    args.output.mkdir(parents=True, exist_ok=False)
    all_rows = []
    curves = []
    trace_cases = 0
    for condition in CONDITIONS:
        condition_curves = read_csv(args.run / f"{condition}_curves.csv")
        curves.extend(condition_curves)
        for seed in ("0", "1", "2"):
            stem = f"{condition}_seed_{seed}"
            source = args.run / f"{stem}_metrics.csv"
            rows = read_csv(source)
            assert len(rows) == 2016
            with np.load(args.run / f"{stem}_traces.npz", allow_pickle=False) as data:
                traces = data["terms"]
            assert traces.shape == (2016, 8, 100, 5)
            assert np.isfinite(traces).all(), (
                "Nonfinite traces require an explicit all-outcome analysis"
            )
            identity_gap = np.abs(traces[..., 0] - traces[..., 1:4].sum(-1))
            identity_scale = np.maximum(1, np.abs(traces[..., :4]).sum(-1))
            assert np.max(identity_gap / identity_scale) <= 2e-6
            assert np.array_equal(traces[:, :, 0, 0], traces[:, :, 0, 1])
            for i, r in enumerate(rows):
                assert int(r["nonfinite_entries"]) == 0
                assert float(traces[i, :, -1, 0].mean()) == float(r["h100_nmse"])
                assert float(traces[i, :, :, 1].mean()) == float(r["teacher_state_nmse"])
                assert float(traces[i, :, :, 0].mean()) == float(r["rollout_auc"])
                for episode in range(8):
                    assert float(traces[i, episode, -1, 0]) == float(r[f"episode_h100_{episode}"])
            trace_cases += len(rows)
            all_rows.extend(rows)
            (args.output / f"{stem}_metrics.csv.gz").write_bytes(
                gzip.compress(source.read_bytes(), mtime=0)
            )
            compress_rows(
                args.output / f"{stem}_curves.csv.gz",
                [r for r in condition_curves if r["seed"] == seed],
            )
    keys = (
        "condition",
        "seed",
        "split",
        "environment",
        "support_collection",
        "query_collection",
        "budget",
        "method",
    )
    assert len(all_rows) == len(grouped(all_rows, keys)) == 18144
    primary = [r for r in all_rows if r["paired_collection"] == "1"]
    assert len(primary) == 6048
    fields = ("condition", "seed", "support_collection", "split", "budget", "method")
    cells = summarize_groups(primary, fields)
    seed_rows = average_groups(cells, ("condition", "seed", "split", "budget", "method"))
    summary = mean_sd_rows(seed_rows, ("condition", "split", "budget", "method"), "seed")
    collection_summary = mean_sd_rows(
        cells, ("condition", "support_collection", "split", "budget", "method"), "seed"
    )
    pooled = summarize_groups(primary, ("condition", "seed", "split", "budget", "method"))
    contrasts = comparisons(cells)
    changes = tradeoffs(primary)
    sensitivity = sensitivities(all_rows)
    for name, rows in (
        ("seed_collection_summary.csv", cells),
        ("seed_summary.csv", seed_rows),
        ("summary.csv", summary),
        ("collection_summary.csv", collection_summary),
        ("pooled_seed_summary.csv", pooled),
        ("paired_contrasts.csv", contrasts),
        ("adaptation_tradeoffs.csv", changes),
        ("crossed_sensitivity.csv", sensitivity),
    ):
        write_csv(args.output / name, rows)
    frozen_checks = 0
    for items in grouped(
        [r for r in all_rows if r["method"].endswith("_frozen")],
        ("condition", "seed", "environment", "query_collection", "method"),
    ).values():
        assert len(items) == 6
        for metric in MAIN_METRICS:
            assert len({r[metric] for r in items}) == 1
        frozen_checks += 1
    originals = {}
    for name, source in {
        "provenance.json": args.run / "provenance.json",
        "protocol.json": Path("configs/cartpole_replication.json"),
        "support_samples.csv": args.run / "support_samples.csv",
    }.items():
        originals[source.as_posix()] = file_hash(source)
        (args.output / name).write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    save_json(args.output / "original_file_hashes.json", originals)
    integrity = {
        "primary_rows": len(primary),
        "crossed_rows": len(all_rows),
        "trace_cases_verified": trace_cases,
        "episode_step_predictions": trace_cases * 8 * 100,
        "frozen_invariance_cases": frozen_checks,
        "nonfinite_trace_entries": 0,
        "maximum_identity_relative_gap": meta["diagnostics"]["maximum_identity_relative_gap"],
        "source_commit": meta["git_commit"],
        "elapsed_seconds": meta["elapsed_seconds"],
        "interpretation": meta["interpretation"],
    }
    save_json(args.output / "integrity.json", integrity)
    figures(summary, collection_summary, curves, args.output)
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )
    print(json.dumps(integrity, indent=2))
    for r in summary:
        if (
            r["split"] == "test_ood"
            and r["budget"] == "20"
            and r["metric"] in ("teacher_state_nmse", "h100_nmse", "h100_p95", "h100_max")
        ):
            print(r["condition"], r["method"], r["metric"], round(r["mean"], 6), round(r["sd"], 6))


if __name__ == "__main__":
    main()
