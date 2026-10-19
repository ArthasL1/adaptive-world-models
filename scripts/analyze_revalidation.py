"""Audit sealed validation choices and summarize the independent frozen-model test."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_alignment import read_csv, read_json, sha256, write_csv

from adaptive_world_models.config import config_hash
from adaptive_world_models.revalidation import STRATEGIES, choose_settings

SPLITS = ("test_single", "test_composition", "test_ood")
TITLES = ("New single-factor tasks", "New in-range combinations", "New out-of-range tasks")
BASE_METRICS = (
    "h1_nmse",
    "h5_nmse",
    "h10_nmse",
    "h20_nmse",
    "start_h10_nmse",
    "h50_nmse",
    "h100_nmse",
    "support_delta_mse",
    "query_delta_mse",
)
TAIL_METRICS = ("h100_p95", "h100_max", "h100_exceedance_fraction")


def audit_validation(run):
    metadata = read_json(run / "validation/provenance.json")
    seal = read_json(run / "selection_seal.json")
    protocol = metadata["config"]
    assert metadata["status"] == "completed" and not metadata["git_dirty"] and not metadata["smoke"]
    assert config_hash(protocol) == seal["protocol_hash"]
    assert metadata["checkpoint_hashes"] == seal["checkpoint_hashes"]
    assert metadata["code_hashes"] == seal["code_hashes"]
    assert (
        sha256(run / "validation_metrics.csv")
        == seal["validation_metrics_sha256"]
        == metadata["metrics_sha256"]
    )
    rows = read_csv(run / "validation_metrics.csv")
    assert len(rows) == 65520
    identity = (
        "seed",
        "method",
        "environment",
        "budget",
        "support_resample",
        "learning_rate",
        "steps",
    )
    assert len({tuple(r[k] for k in identity) for r in rows}) == len(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["seed"], r["method"], r["budget"]].append(r)
    selected = []
    for (seed, method, budget), records in grouped.items():
        expected = choose_settings(records)
        assert expected == seal["selections"][seed][method][budget]
        for strategy, settings in expected.items():
            selected.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "budget": int(budget),
                    "strategy": strategy,
                    **settings,
                }
            )
    assert len(selected) == 54
    return metadata, seal, rows, selected


def summarize_records(rows):
    output = {m: float(np.mean([float(r[m]) for r in rows])) for m in BASE_METRICS}
    errors = np.asarray([float(r[f"episode_h100_{i}"]) for r in rows for i in range(8)])
    finite = np.isfinite(errors)
    output.update(
        h100_p95=float(np.quantile(errors, 0.95)) if finite.all() else float("inf"),
        h100_max=float(np.max(errors)) if finite.all() else float("inf"),
        h100_exceedance_fraction=float(np.mean((errors > 1.0) | ~finite)),
        nonfinite_episode_predictions=int(np.count_nonzero(~finite)),
        episode_predictions=len(errors),
    )
    return output


def grouped_summary(rows, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return [
        {**dict(zip(fields, key, strict=True)), **summarize_records(values)}
        for key, values in groups.items()
    ]


def seed_aggregate(rows):
    fields = ("method", "strategy", "split", "budget")
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    result = []
    for key, records in groups.items():
        assert len(records) == 3
        for metric in (*BASE_METRICS, *TAIL_METRICS):
            values = np.asarray([r[metric] for r in records])
            result.append(
                {
                    **dict(zip(fields, key, strict=True)),
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if np.isfinite(values).all() else float("inf"),
                    "n_seeds": len(values),
                }
            )
    return result


def comparisons(seeds):
    lookup = {(r["seed"], r["method"], r["strategy"], r["split"], r["budget"]): r for r in seeds}
    result = []
    for r in seeds:
        targets = []
        if r["method"] == "maml":
            targets.append(
                (
                    "maml_minus_finetune",
                    lookup[r["seed"], "pretrained", r["strategy"], r["split"], r["budget"]],
                )
            )
        if r["strategy"] == "balanced_repeated":
            for baseline in ("legacy_fixed", "single_draw", "single_repeated", "frozen"):
                targets.append(
                    (
                        f"balanced_minus_{baseline}",
                        lookup[r["seed"], r["method"], baseline, r["split"], r["budget"]],
                    )
                )
        for contrast, reference in targets:
            for metric in ("h10_nmse", "h100_nmse", "h100_p95"):
                result.append(
                    {k: r[k] for k in ("seed", "method", "strategy", "split", "budget")}
                    | {
                        "contrast": contrast,
                        "metric": metric,
                        "value": r[metric],
                        "reference": reference[metric],
                        "difference": r[metric] - reference[metric],
                    }
                )
    return result


def boundaries(environment_rows, protocol):
    lookup = {
        (r["seed"], r["method"], r["strategy"], r["environment"], r["budget"]): r
        for r in environment_rows
    }
    records = []
    for split, tasks in protocol["test_environments"].items():
        for specification in tasks:
            for budget in protocol["budgets"]:
                row = {
                    "split": split,
                    "environment": specification["id"],
                    "budget": budget,
                    **{
                        k: specification[k]
                        for k in ("actuator_scale", "damping_addition", "shift_family")
                    },
                }
                for metric in ("h10_nmse", "h100_nmse"):
                    a = [
                        lookup[
                            str(s), "maml", "balanced_repeated", specification["id"], str(budget)
                        ][metric]
                        for s in (0, 1, 2)
                    ]
                    b = [
                        lookup[
                            str(s),
                            "pretrained",
                            "balanced_repeated",
                            specification["id"],
                            str(budget),
                        ][metric]
                        for s in (0, 1, 2)
                    ]
                    row.update(
                        {
                            f"maml_{metric}": float(np.mean(a)),
                            f"finetune_{metric}": float(np.mean(b)),
                            f"maml_seed_wins_{metric}": sum(
                                x < y for x, y in zip(a, b, strict=True)
                            ),
                        }
                    )
                records.append(row)
    return records


def figures(summary, task_rows, output):
    lookup = {
        (r["method"], r["strategy"], r["split"], r["budget"], r["metric"]): r for r in summary
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, metric in enumerate(("h10_nmse", "h100_nmse")):
            ax = axes[row, col]
            for method, label, color in (
                ("maml", "MAML", "C0"),
                ("pretrained", "Fine-tuning", "C1"),
            ):
                for strategy, style in (("balanced_repeated", "-"), ("frozen", "--")):
                    values = [
                        lookup[method, strategy, split, str(k), metric] for k in (20, 100, 200)
                    ]
                    y, sd = (
                        np.array([r["mean"] for r in values]),
                        np.array([r["sd"] for r in values]),
                    )
                    ax.plot(
                        range(3),
                        y,
                        style,
                        marker="o",
                        color=color,
                        label=label + (" (frozen)" if strategy == "frozen" else ""),
                    )
                    if strategy == "balanced_repeated" and np.isfinite(y + sd).all():
                        ax.fill_between(
                            range(3), np.maximum(y - sd, 1e-8), y + sd, color=color, alpha=0.12
                        )
            ax.set_xticks(range(3), (20, 100, 200))
            ax.set_yscale("log")
            ax.set_xlabel("Support transitions")
            ax.set_title(title)
            ax.set_ylabel(metric.replace("_nmse", " NMSE").upper())
            ax.grid(alpha=0.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.suptitle(
        "Independent tasks: expanded validation frozen before test collection\nMean +/- training-seed SD; ten support draws per task; H10 and H100 use different start cohorts"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"independent_test.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    strategies = STRATEGIES[:4]
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, metric in enumerate(("h10_nmse", "h100_nmse")):
            ax = axes[row, col]
            for method, label in (("maml", "MAML"), ("pretrained", "Fine-tuning")):
                values = [
                    lookup[method, strategy, split, "100", metric]["mean"]
                    for strategy in strategies
                ]
                ax.plot(range(4), values, marker="o", label=label)
            ax.set_xticks(
                range(4),
                ("Legacy", "Single\n1 draw", "Single\n10 draws", "Balanced\n10 draws"),
                fontsize=8,
            )
            ax.set_title(title)
            ax.set_ylabel(metric.replace("_nmse", " NMSE").upper())
            ax.set_ylim(0, 1.15 * max(float(np.max(line.get_ydata())) for line in ax.lines))
            ax.grid(alpha=0.2)
    axes[0, -1].legend()
    fig.suptitle(
        "Selection-protocol ladder at K=100\nAll strategies specified before test; vertical axes start at zero"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"selection_ladder.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    from matplotlib.colors import TwoSlopeNorm

    for ax, metric in zip(axes, ("h10_nmse", "h100_nmse"), strict=True):
        data = [r for r in task_rows if r["budget"] == 100]
        gaps = np.log10([r[f"maml_{metric}"] / r[f"finetune_{metric}"] for r in data])
        limit = max(float(np.max(np.abs(gaps[np.isfinite(gaps)]))), 0.1)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        for split, marker, label in zip(
            SPLITS, ("o", "s", "^"), ("Single", "Combination", "Out of range"), strict=True
        ):
            selected = [i for i, r in enumerate(data) if r["split"] == split]
            scatter = ax.scatter(
                [data[i]["actuator_scale"] for i in selected],
                [data[i]["damping_addition"] for i in selected],
                c=gaps[selected],
                cmap="RdBu_r",
                norm=norm,
                marker=marker,
                s=75,
                edgecolor="black",
                linewidth=0.4,
                label=label,
            )
        for gain in (0.6, 1.4):
            ax.axvline(gain, color="gray", linestyle=":", alpha=0.5)
        ax.axhline(0.2, color="gray", linestyle=":", alpha=0.5)
        ax.set_xlabel("Actuator gain multiplier")
        ax.set_ylabel("Added damping")
        ax.set_title(metric.replace("_nmse", " NMSE").upper())
        fig.colorbar(scatter, ax=ax, label="log10(MAML / fine-tuning): blue favors MAML")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], linestyle="none", marker=marker, color="gray", label=label)
            for marker, label in zip(
                ("o", "s", "^"), ("Single", "Combination", "Out of range"), strict=True
            )
        ],
        loc="outside lower center",
        ncol=3,
    )
    fig.suptitle(
        "Conditional task map at K=100: expanded validation\nEach point averages three training seeds and ten support draws; associations are not causal effects"
    )
    for ext in ("png", "pdf"):
        fig.savefig(output / f"task_boundaries.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/cartpole_revalidation_v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    validation, seal, validation_rows, selections = audit_validation(args.run)
    args.output.mkdir(parents=True)
    shutil.copy2(args.run / "selection_seal.json", args.output / "selection_seal.json")
    write_csv(args.output / "selected_settings.csv", selections)
    if args.selection_only:
        print("Verified and archived all 54 validation-only settings before test collection.")
        return
    test = read_json(args.run / "test/provenance.json")
    assert test["status"] == "completed" and not test["git_dirty"] and not test["smoke"]
    assert test["config"] == validation["config"]
    assert test["selection_seal_sha256"] == sha256(args.run / "selection_seal.json")
    assert test["checkpoint_hashes"] == validation["checkpoint_hashes"] == seal["checkpoint_hashes"]
    assert test["code_hashes"] == validation["code_hashes"]
    assert sha256(args.run / "test_metrics.csv") == test["metrics_sha256"]
    rows = read_csv(args.run / "test_metrics.csv")
    identity = ("seed", "method", "strategy", "environment", "budget", "support_resample")
    assert len(rows) == len({tuple(r[k] for k in identity) for r in rows}) == 25200
    same_settings = {}
    repeated_settings_checks = 0
    for r in rows:
        key = tuple(
            r[k]
            for k in (
                "seed",
                "method",
                "environment",
                "budget",
                "support_resample",
                "learning_rate",
                "steps",
            )
        )
        result = {k: v for k, v in r.items() if k != "strategy"}
        if key in same_settings:
            assert result == same_settings[key]
            repeated_settings_checks += 1
        same_settings[key] = result
    protocol = validation["config"]
    for r in rows:
        if r["strategy"] == "legacy_fixed":
            selected = protocol["legacy_adaptation"]
        elif r["strategy"] == "frozen":
            selected = {"learning_rate": 0, "steps": 0}
        else:
            selected = seal["selections"][r["seed"]][r["method"]][r["budget"]][r["strategy"]]
        assert (
            float(r["learning_rate"]) == selected["learning_rate"]
            and int(r["steps"]) == selected["steps"]
        )
    fields = ("seed", "method", "strategy", "split", "budget")
    seeds = grouped_summary(rows, fields)
    environments = grouped_summary(rows, (*fields, "environment"))
    draws = grouped_summary(rows, (*fields, "support_resample"))
    summary = seed_aggregate(seeds)
    task_rows = boundaries(environments, protocol)
    for name, records in (
        ("seed_metrics.csv", seeds),
        ("summary.csv", summary),
        ("environment_metrics.csv", environments),
        ("support_draw_metrics.csv", draws),
        ("paired_comparisons.csv", comparisons(seeds)),
        ("task_boundaries.csv", task_rows),
    ):
        write_csv(args.output / name, records)
    hashes = {}
    for stage, records, metadata in (
        ("validation", validation_rows, validation),
        ("test", rows, test),
    ):
        destination = args.output / stage
        destination.mkdir()
        shutil.copy2(args.run / stage / "provenance.json", destination / "provenance.json")
        groups = defaultdict(list)
        for r in records:
            groups[r["seed"], r["method"], r["split"]].append(r)
        for (seed, method, split), values in groups.items():
            path = destination / f"seed_{seed}_{method}_{split}.csv"
            write_csv(path, values)
            assert read_csv(path) == values
            hashes[path.relative_to(args.output).as_posix()] = sha256(path)
    figures(summary, task_rows, args.output)
    verification = {
        "analysis_sha256": sha256(Path(__file__)),
        "helper_sha256": sha256(Path(__file__).with_name("analyze_alignment.py")),
        "validation_source_commit": validation["git_commit"],
        "test_source_commit": test["git_commit"],
        "selection_seal_sha256": sha256(args.run / "selection_seal.json"),
        "validation_metrics_sha256": sha256(args.run / "validation_metrics.csv"),
        "test_metrics_sha256": sha256(args.run / "test_metrics.csv"),
        "archived_metrics_hashes": hashes,
        "checks": {
            "validation_selection_recomputed": True,
            "all_test_settings_match_seal": True,
            "unchanged_source_checkpoints_and_execution_code": True,
            "raw_metrics_lossless_csv_archive": True,
            "all_stages_completed_from_clean_source": True,
            "identical_settings_produce_identical_metrics_across_strategies": True,
        },
        "repeated_settings_checks": repeated_settings_checks,
        "validation_rows": len(validation_rows),
        "test_rows": len(rows),
        "nonfinite_h100_episode_predictions_in_primary_strategy": sum(
            int(r["h100_nonfinite"]) for r in rows if r["strategy"] == "balanced_repeated"
        ),
        "interpretation": "Three trained seeds; repeated supports and repeated predictions of query episodes are not independent model or episode replications.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(
        f"Verified {len(validation_rows)} validation scores and {len(rows)} independent-test records."
    )


if __name__ == "__main__":
    main()
