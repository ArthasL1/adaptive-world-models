"""Archive sealed selection and evaluate the predeclared conservative-update gate."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_world_models.conservative import (
    METRICS,
    choose_strength,
    groups,
    read_csv,
    summarize_cells,
    tree_hashes,
)
from adaptive_world_models.data import file_hash
from adaptive_world_models.replication import checkpoint_lock, write_csv
from adaptive_world_models.revalidation import code_hashes, save_json


def average(rows, fields):
    return [
        {
            **dict(zip(fields, identity, strict=True)),
            **{m: float(np.mean([float(r[m]) for r in items])) for m in METRICS},
        }
        for identity, items in groups(rows, fields).items()
    ]


def mean_sd(rows, fields, replicate):
    result = []
    for identity, items in groups(rows, fields).items():
        assert len(items) == 3
        for metric in METRICS:
            values = [float(r[metric]) for r in items]
            result.append(
                {
                    **dict(zip(fields, identity, strict=True)),
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    **{f"{replicate}_{r[replicate]}": float(r[metric]) for r in items},
                }
            )
    return result


def decision_gate(cells, selected, protocol):
    results = {}
    for method in ("maml", "finetune"):
        checks = []

        def check(name, passed, selected_value=None, reference_value=None, checks=checks):
            checks.append(
                {
                    "criterion": name,
                    "passed": bool(passed),
                    "selected": selected_value,
                    "reference": reference_value,
                }
            )

        strength = selected[f"{method}:20"]["strength"]
        check("interior_strength", 0 < strength < 1, strength)
        primary = [
            r
            for r in cells
            if r["method"] == method and r["split"] == "test_ood" and r["budget"] == "20"
        ]
        for axis in ("seed", "collection"):
            for index in ("0", "1", "2"):
                subset = [r for r in primary if r[axis] == index]
                for metric in ("h100_nmse", "h100_p95"):
                    a = np.mean([r[metric] for r in subset if r["variant"] == "selected"])
                    b = np.mean([r[metric] for r in subset if r["variant"] == "full"])
                    check(f"{axis}_{index}_{metric}_improves", a < b, float(a), float(b))
        a = np.mean([r["h100_max"] for r in primary if r["variant"] == "selected"])
        b = np.mean([r["h100_max"] for r in primary if r["variant"] == "full"])
        check("primary_maximum_does_not_increase", a <= b, float(a), float(b))
        for metric in ("h100_nmse", "h100_p95"):
            a = np.mean([r[metric] for r in primary if r["variant"] == "selected"])
            b = np.mean([r[metric] for r in primary if r["variant"] == "frozen"])
            check(f"primary_{metric}_no_worse_than_frozen", a <= b, float(a), float(b))
        harm = protocol["decision_gate"]["secondary_and_inrange_max_relative_harm"]
        for split, budget in [
            ("test_ood", "100"),
            ("test_single", "20"),
            ("test_single", "100"),
            ("test_composition", "20"),
            ("test_composition", "100"),
        ]:
            subset = [
                r
                for r in cells
                if r["method"] == method and r["split"] == split and r["budget"] == budget
            ]
            for metric in ("h100_nmse", "h100_p95"):
                a = np.mean([r[metric] for r in subset if r["variant"] == "selected"])
                b = np.mean([r[metric] for r in subset if r["variant"] == "full"])
                check(
                    f"{split}_K{budget}_{metric}_harm_guard",
                    a <= (1 + harm) * b,
                    float(a),
                    float(b),
                )
        results[method] = {"passed": all(r["passed"] for r in checks), "checks": checks}
    results["action"] = (
        "Report the consistent bounded MAML improvement before further intervention."
        if results["maml"]["passed"]
        else protocol["decision_gate"]["failure_action"]
    )
    return results


def contrasts(cells):
    fields = ("seed", "collection", "split", "budget", "method")
    result = []
    for identity, items in groups(cells, fields).items():
        lookup = {r["variant"]: r for r in items}
        for reference in ("full", "frozen"):
            for metric in METRICS:
                a, b = lookup["selected"][metric], lookup[reference][metric]
                result.append(
                    {
                        **dict(zip(fields, identity, strict=True)),
                        "reference_variant": reference,
                        "metric": metric,
                        "selected": a,
                        "reference": b,
                        "difference": a - b,
                        "relative_change_percent": 100 * (a / b - 1) if b else "",
                    }
                )
    return result


def compress_csv(path, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def plot_selection(scores, selected, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for i, method in enumerate(("maml", "finetune")):
        for j, budget in enumerate(("20", "100")):
            ax = axes[i, j]
            subset = [r for r in scores if r["method"] == method and r["budget"] == budget]
            for split in ("validation_single", "validation_composition", "validation_ood"):
                rows = sorted(
                    [r for r in subset if r["split"] == split], key=lambda r: float(r["strength"])
                )
                ax.plot(
                    [float(r["strength"]) for r in rows],
                    [float(r["score"]) for r in rows],
                    marker="o",
                    label=split[11:],
                )
            ax.axvline(
                selected[f"{method}:{budget}"]["strength"],
                color="black",
                linestyle="--",
                label="Selected",
            )
            ax.axhline(1, color="gray", linewidth=0.7)
            ax.set_title(f"{method}, K={budget}")
            ax.set_xlabel("Fraction of full parameter displacement")
            ax.set_ylabel("Mean/p95 score relative to full update")
            ax.grid(alpha=0.2)
    fig.suptitle("Independent validation only: equal-group score with a maximum-error guard")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"validation_selection.{ext}", dpi=180)
    plt.close(fig)


def plot_test(summary, curves, output):
    lookup = {
        (r["method"], r["variant"], r["budget"], r["metric"]): r
        for r in summary
        if r["split"] == "test_ood"
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, budget in enumerate(("20", "100")):
        for j, metric in enumerate(("h100_nmse", "h100_p95", "h100_max")):
            ax = axes[i, j]
            for method, offset in (("maml", -0.17), ("finetune", 0.17)):
                values = [
                    lookup[method, variant, budget, metric]
                    for variant in ("frozen", "full", "selected")
                ]
                ax.bar(
                    np.arange(3) + offset,
                    [r["mean"] for r in values],
                    0.32,
                    yerr=[r["sd"] for r in values],
                    capsize=3,
                    label=method,
                )
            ax.set_xticks(range(3), ("Frozen", "Full", "Selected"))
            ax.set_title(f"K={budget}: {metric}")
            ax.set_ylabel("State NMSE")
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Fresh out-of-range tasks: mean and episode tails\nBars show mean +/- training-seed SD after averaging three collections"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"test_mean_and_tails.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    selected = [r for r in curves if r["split"] == "test_ood" and r["budget"] == "20"]
    grouped = groups(selected, ("method", "variant", "step"))
    for ax, method in zip(axes, ("maml", "finetune"), strict=True):
        for variant in ("frozen", "full", "selected"):
            ax.plot(
                range(1, 101),
                [
                    np.mean([float(r["rollout"]) for r in grouped[method, variant, str(h)]])
                    for h in range(1, 101)
                ],
                label=variant,
            )
        ax.set_title(method)
        ax.set_xlabel("Recursive prediction horizon")
        ax.set_ylabel("State NMSE")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
    fig.suptitle("Out-of-range K=20: common-start prediction curves")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"test_error_curves.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_conservative_v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.run / args.stage
    meta = json.loads((source / "provenance.json").read_text())
    protocol = meta["config"]
    assert meta["status"] == "completed" and not meta["smoke"] and not meta["git_dirty"]
    assert checkpoint_lock(protocol) == meta["checkpoint_lock"]
    current = code_hashes()
    assert all(current[k] == v for k, v in meta["code_hashes"].items())
    for name, digest in meta["output_hashes"].items():
        assert file_hash(source / name) == digest
    args.output.mkdir(parents=True, exist_ok=False)
    all_rows, curve_rows, count = [], read_csv(source / "curves.csv"), 0
    for seed in range(3):
        rows = read_csv(source / f"seed_{seed}_metrics.csv")
        with np.load(source / f"seed_{seed}_traces.npz", allow_pickle=False) as archive:
            values = archive["terms"]
        assert values.shape == (len(rows), 8, 100, 5) and np.isfinite(values).all()
        assert np.array_equal(values[:, :, 0, 0], values[:, :, 0, 1])
        gap = np.abs(values[..., 0] - values[..., 1:4].sum(-1))
        assert np.max(gap / np.maximum(1, np.abs(values[..., :4]).sum(-1))) < 2e-6
        for i, row in enumerate(rows):
            assert float(values[i, :, -1, 0].mean()) == float(row["h100_nmse"])
            assert float(values[i, :, :, 1].mean()) == float(row["teacher_state_nmse"])
            assert float(values[i, :, :, 0].mean()) == float(row["rollout_auc"])
            assert all(
                float(values[i, e, -1, 0]) == float(row[f"episode_h100_{e}"]) for e in range(8)
            )
            assert np.isclose(
                float(row["displacement_norm"]),
                float(row["strength"]) * float(row["full_displacement_norm"]),
                rtol=2e-5,
                atol=2e-7,
            )
        count += len(rows)
        all_rows.extend(rows)
        (args.output / f"seed_{seed}_metrics.csv.gz").write_bytes(
            gzip.compress((source / f"seed_{seed}_metrics.csv").read_bytes(), mtime=0)
        )
        compress_csv(
            args.output / f"seed_{seed}_curves.csv.gz",
            [r for r in curve_rows if r["seed"] == str(seed)],
        )
    assert all_rows == read_csv(source / "metrics.csv")
    frozen_checks = 0
    for items in groups(
        [r for r in all_rows if float(r["strength"]) == 0],
        ("seed", "collection", "split", "environment", "method"),
    ).values():
        for metric in METRICS:
            assert len({r[metric] for r in items}) == 1
        frozen_checks += 1
    for items in groups(
        all_rows, ("seed", "collection", "split", "environment", "budget", "method", "strength")
    ).values():
        for metric in METRICS:
            assert len({r[metric] for r in items}) == 1
    cells = summarize_cells(all_rows)
    fields = ("split", "budget", "method", "variant", "strength")
    seeds = average(cells, ("seed", *fields))
    summary = mean_sd(seeds, fields, "seed")
    collections = mean_sd(cells, ("collection", *fields), "seed")
    for name, rows in (
        ("seed_collection_summary.csv", cells),
        ("seed_summary.csv", seeds),
        ("summary.csv", summary),
        ("collection_summary.csv", collections),
    ):
        write_csv(args.output / name, rows)
    seal = json.loads((args.run / "selection_seal.json").read_text())
    assert seal["validation_output_hashes"] == tree_hashes(args.run / "validation")
    if args.stage == "validation":
        selected, scores = choose_strength(all_rows, protocol["strengths"])
        assert selected == seal["selected"]
        write_csv(args.output / "selection_scores.csv", scores)
        plot_selection(read_csv(args.output / "selection_scores.csv"), selected, args.output)
    else:
        assert meta["selected"] == seal["selected"]
        gate = decision_gate(cells, seal["selected"], protocol)
        save_json(args.output / "decision_gate.json", gate)
        write_csv(args.output / "paired_contrasts.csv", contrasts(cells))
        plot_test(summary, curve_rows, args.output)
        print(json.dumps({m: gate[m]["passed"] for m in ("maml", "finetune")}))
        print(gate["action"])
    originals = {}
    for name, path in {
        "provenance.json": source / "provenance.json",
        "support_samples.csv": source / "support_samples.csv",
        "selection_seal.json": args.run / "selection_seal.json",
    }.items():
        originals[str(path)] = file_hash(path)
        (args.output / name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    save_json(args.output / "protocol.json", protocol)
    save_json(args.output / "original_file_hashes.json", originals)
    integrity = {
        "records": count,
        "episode_step_predictions": count * 800,
        "frozen_invariance_groups": frozen_checks,
        "nonfinite_entries": 0,
        "source_commit": meta["git_commit"],
        "elapsed_seconds": meta["elapsed_seconds"],
        "maximum_identity_relative_gap": meta["diagnostics"]["maximum_identity_relative_gap"],
    }
    save_json(args.output / "integrity.json", integrity)
    save_json(
        args.output / "archive_hashes.json",
        {p.name: file_hash(p) for p in sorted(args.output.iterdir())},
    )
    print(json.dumps(integrity))


if __name__ == "__main__":
    main()
