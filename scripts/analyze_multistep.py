"""Archive the predeclared outer-loss matrix and verify matched controls."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_alignment import (
    differences,
    harm_counts,
    read_csv,
    read_json,
    seed_summaries,
    sha256,
    tails,
    write_csv,
)

from adaptive_world_models.stability import describe_errors

CONDITIONS = ["single", "teacher", "rollout"]
LABELS = ["Single step", "Teacher forced 10", "Open loop 10"]
SPLITS = ["test_id", "test_composition", "test_ood"]
TITLES = ["Single-factor shifts", "Unseen combinations", "Out-of-range shifts"]
METHODS = [("maml", "MAML"), ("finetune", "Pooled + fine-tune")]


def paired_changes(means):
    fields = ("cohort", "seed", "split", "method", "support_budget", "horizon")
    lookup = {(r["condition"], tuple(r[k] for k in fields)): r["nmse"] for r in means}
    records = []
    for before, after in (("single", "teacher"), ("single", "rollout"), ("teacher", "rollout")):
        for row in means:
            if row["condition"] != before or row["method"] not in ("maml", "finetune"):
                continue
            key = tuple(row[k] for k in fields)
            a, b = row["nmse"], lookup[after, key]
            records.append(
                {
                    "contrast": f"{before}_to_{after}",
                    **dict(zip(fields, key, strict=True)),
                    "before_nmse": a,
                    "after_nmse": b,
                    "difference": b - a,
                    "relative_change_percent": 100 * (b / a - 1),
                }
            )
    return records


def worst_environments(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["cohort"] != "long_rollout":
            continue
        for split in (row["split"], "all_environments"):
            key = (row["condition"], row["seed"], split, row["method"], row["horizon"])
            groups[key].append(row)
    fields = ("condition", "seed", "split", "method", "horizon")
    result = []
    for key, records in groups.items():
        worst = max(records, key=lambda r: float(r["nmse"]))
        result.append(
            {
                **dict(zip(fields, key, strict=True)),
                "environment": worst["environment"],
                "nmse": worst["nmse"],
            }
        )
    return result


def figures(summary, tail_rows, output):
    def values(c, cohort, split, method, horizon):
        found = [
            r
            for r in summary
            if r["condition"] == c
            and r["cohort"] == cohort
            and r["split"] == split
            and r["method"] == method
            and r["horizon"] == str(horizon)
            and r["support_budget"] == "100"
        ]
        assert len(found) == 1
        return found[0]["mean"], found[0]["sd"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, (cohort, horizon) in enumerate((("primary", 10), ("long_rollout", 100))):
            ax = axes[row, col]
            for method, label in METHODS:
                scores = np.asarray([values(c, cohort, split, method, horizon) for c in CONDITIONS])
                ax.errorbar(
                    range(3), scores[:, 0], yerr=scores[:, 1], marker="o", capsize=3, label=label
                )
            ax.set_xticks(range(3), LABELS, rotation=12, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.2)
            if col == 0:
                ax.set_ylabel(f"H{horizon} normalized state MSE")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle(
        "Outer loss ablation: mean +/- training-seed SD, target budget 100\nTop: 40 query starts/environment; bottom: 8 common episode starts/environment"
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"loss_comparison.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    horizons = [1, 5, 10, 20, 50, 100]
    for row, (method, label) in enumerate(METHODS):
        for col, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
            ax = axes[row, col]
            for condition, name in zip(CONDITIONS, LABELS, strict=True):
                ax.plot(
                    horizons,
                    [values(condition, "long_rollout", split, method, h)[0] for h in horizons],
                    marker="o",
                    label=name,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{label}\n{title}", fontsize=9)
            ax.set_xlabel("Prediction horizon")
            ax.grid(alpha=0.2)
            if col == 0:
                ax.set_ylabel("Normalized state MSE")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Matched episode starts: mean over three training seeds, target budget 100")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"long_rollout_curves.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, field, label in zip(
        axes,
        ("p95_nmse", "max_nmse", "episodes_above_threshold"),
        ("95th percentile NMSE", "Maximum NMSE", "Episodes with NMSE > 1 (of 64)"),
        strict=True,
    ):
        for method, name in METHODS:
            scores = np.asarray(
                [
                    [
                        float(
                            next(
                                r[field]
                                for r in tail_rows
                                if r["condition"] == c
                                and r["seed"] == str(s)
                                and r["split"] == "all_environments"
                                and r["method"] == method
                                and int(r["horizon"]) == 100
                            )
                        )
                        for c in CONDITIONS
                    ]
                    for s in (0, 1, 2)
                ]
            )
            line = ax.plot(range(3), scores.mean(0), marker="o", label=name)[0]
            for series in scores:
                ax.plot(range(3), series, marker=".", alpha=0.3, color=line.get_color())
        ax.set_xticks(range(3), LABELS, rotation=12, ha="right", fontsize=8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle(
        "H100 episode tails: thin lines are paired training seeds; thick lines are means\nPercentiles pool 64 matched episode predictions within each seed"
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"episode_tails.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    rows, details, configs, checkpoints, losses, costs = [], [], {}, {}, {}, []
    manifests, inputs, revisions = [], [], set()
    for condition in CONDITIONS:
        source = args.runs / f"cartpole_multistep_{condition}"
        provenance = read_json(source / "provenance.json")
        assert provenance["status"] == "completed" and not provenance["git_dirty"]
        assert provenance["config"]["training"]["seeds"] == [0, 1, 2]
        configs[condition] = provenance["config"]
        manifests.append(provenance["data_manifest"])
        revisions.add(provenance["git_commit"])
        selected = read_json(source / "adaptation_selection.json")
        for methods in selected.values():
            for method, record in methods.items():
                fixed = configs[condition]["evaluation"]["fixed_adaptation"][method]
                assert record["selection_mode"] == "fixed_prior_validation_choice"
                assert all(record["selected"][k] == fixed[k] for k in ("learning_rate", "steps"))
        destination = args.output / "runs" / source.name
        destination.mkdir(parents=True)
        for name, cohort, count in (
            ("metrics.csv", "primary", 1728),
            ("stability.csv", "long_rollout", 864),
        ):
            records = read_csv(source / name)
            assert len(records) == count
            keys = [
                tuple(
                    r[k]
                    for k in ("seed", "split", "environment", "method", "support_budget", "horizon")
                )
                for r in records
            ]
            assert len(set(keys)) == count
            rows.extend({"condition": condition, "cohort": cohort, **r} for r in records)
        recorded = read_json(source / "stability_details.json")
        details.extend({"condition": condition, **r} for r in recorded)
        lookup = {
            tuple(str(r[k]) for k in ("seed", "environment", "method", "horizon")): r
            for r in rows
            if r["condition"] == condition and r["cohort"] == "long_rollout"
        }
        for item in recorded:
            key = tuple(str(item[k]) for k in ("seed", "environment", "method", "horizon"))
            assert all(
                float(lookup[key][k]) == v
                for k, v in describe_errors(item["episode_errors"], 1.0).items()
            )
        for path in source.rglob("*"):
            if path.is_file() and path.suffix != ".pt":
                relative = path.relative_to(source)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                inputs.append(
                    {
                        "path": str(target.relative_to(args.output)).replace("\\", "/"),
                        "sha256": sha256(target),
                    }
                )
        for seed in (0, 1, 2):
            for method in ("pretrained", "maml"):
                path = source / f"seed_{seed}" / f"{method}.pt"
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                metadata = {k: v for k, v in checkpoint.items() if k != "state_dict"}
                checkpoints[f"{condition}/{seed}/{method}"] = {
                    **metadata,
                    "file_sha256": sha256(path),
                }
                log = source / f"seed_{seed}" / f"{method}_training.jsonl"
                losses[condition, seed, method] = [
                    json.loads(line)["loss"] for line in log.read_text().splitlines()
                ]
                costs.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "method": method,
                        **{
                            k: metadata[k]
                            for k in (
                                "best_iteration",
                                "validation_score",
                                "elapsed_seconds",
                                "source_transition_draws",
                                "outer_target_terms",
                            )
                        },
                    }
                )
    assert len(revisions) == 1 and all(m == manifests[0] for m in manifests)
    assert differences(configs["single"], configs["teacher"]) == [
        "experiment",
        "training.outer_objective.horizon",
        "training.outer_objective.mode",
    ]
    assert differences(configs["teacher"], configs["rollout"]) == [
        "experiment",
        "training.outer_objective.mode",
    ]
    legacy = args.runs / "cartpole_alignment_full"
    old = read_json(legacy / "provenance.json")
    assert differences(old["config"], configs["single"]) == [
        "experiment",
        "training.outer_objective",
    ]
    assert old["data_manifest"] == manifests[0]
    for name in (
        "metrics.csv",
        "stability.csv",
        "stability_details.json",
        "adaptation_selection.json",
    ):
        assert (legacy / name).read_bytes() == (
            args.runs / "cartpole_multistep_single" / name
        ).read_bytes()
    for seed in (0, 1, 2):
        for method in ("pretrained", "maml"):
            metadata = [checkpoints[f"{c}/{seed}/{method}"] for c in CONDITIONS]
            assert len({m["sample_stream_sha256"] for m in metadata}) == 1
            assert metadata[1]["outer_target_terms"] == metadata[2]["outer_target_terms"]
            assert len({m["source_transition_draws"] for m in metadata}) == 1
            original = torch.load(
                legacy / f"seed_{seed}" / f"{method}.pt", weights_only=True, map_location="cpu"
            )
            assert all(
                metadata[0][k] == original[k]
                for k in ("final_state_sha256", "selected_state_sha256")
            )
            original_losses = [
                json.loads(line)["loss"]
                for line in (legacy / f"seed_{seed}" / f"{method}_training.jsonl")
                .read_text()
                .splitlines()
            ]
            assert losses["single", seed, method] == original_losses
    for control in ("persistence", "random_init"):
        reference = [
            {k: v for k, v in r.items() if k != "condition"}
            for r in rows
            if r["condition"] == "single" and r["method"] == control
        ]
        for condition in CONDITIONS[1:]:
            assert reference == [
                {k: v for k, v in r.items() if k != "condition"}
                for r in rows
                if r["condition"] == condition and r["method"] == control
            ]
    expanded = rows + [{**r, "split": "all_environments"} for r in rows]
    means, summary = seed_summaries(expanded)
    tail_rows = tails(details)
    write_csv(args.output / "seed_means.csv", means)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "paired_changes.csv", paired_changes(means))
    write_csv(args.output / "episode_tail_statistics.csv", tail_rows)
    write_csv(args.output / "worst_environment.csv", worst_environments(rows))
    write_csv(args.output / "harm_counts.csv", harm_counts(rows))
    write_csv(args.output / "training_costs.csv", costs)
    figures(summary, tail_rows, args.output)
    verification = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "helper_script_sha256": sha256(Path(__file__).with_name("analyze_alignment.py")),
        "source_commit": next(iter(revisions)),
        "inputs": inputs,
        "checkpoints": checkpoints,
        "legacy_reference_provenance_sha256": sha256(legacy / "provenance.json"),
        "checks": {
            "only_predeclared_config_differences": True,
            "same_source_revision_clean_checkout_data_and_deployment_settings": True,
            "sample_streams_identical_across_three_objectives": True,
            "teacher_and_rollout_have_identical_target_counts": True,
            "single_step_matches_legacy_states_losses_and_metrics_exactly": True,
            "unchanged_persistence_and_random_initialization_controls": True,
            "all_episode_statistics_recomputed_without_dropping_failures": True,
        },
        "primary_rows": sum(r["cohort"] == "primary" for r in rows),
        "long_rollout_rows": sum(r["cohort"] == "long_rollout" for r in rows),
        "nonfinite_episode_predictions": sum(
            not np.isfinite(v) for r in details for v in r["episode_errors"]
        ),
        "interpretation": "Descriptive fixed-development-set results; three training seeds are not population replicates or a control stability guarantee.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"Verified and archived {len(rows)} metric rows to {args.output}")


if __name__ == "__main__":
    main()
