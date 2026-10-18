"""Archive controlled alignment experiments and summarize finite-horizon stability."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt

from adaptive_world_models.stability import describe_errors

CONDITIONS = ["h1", "h10", "support", "full"]
SPLITS = ["test_id", "test_composition", "test_ood"]
LABELS = ["H1 selector", "H10 selector", "+ 100 support", "+ aligned SGD"]
TITLES = ["Single-factor shifts", "Unseen combinations", "Out-of-range shifts"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences(left, right, prefix=""):
    result = []
    for key in sorted(set(left) | set(right)):
        name = f"{prefix}.{key}" if prefix else key
        a, b = left.get(key), right.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            result.extend(differences(a, b, name))
        elif a != b:
            result.append(name)
    return result


def seed_summaries(rows):
    fields = ("condition", "cohort", "seed", "split", "method", "support_budget", "horizon")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[k]) for k in fields)].append(float(row["nmse"]))
    means = [
        {**dict(zip(fields, key, strict=True)), "nmse": float(np.mean(values))}
        for key, values in groups.items()
    ]
    groups = defaultdict(list)
    fields = tuple(k for k in fields if k != "seed")
    for row in means:
        groups[tuple(row[k] for k in fields)].append(row["nmse"])
    summary = [
        {
            **dict(zip(fields, key, strict=True)),
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
            "n_seeds": len(values),
        }
        for key, values in groups.items()
    ]
    return means, summary


def harm_counts(rows):
    indexed = {}
    fields = ("condition", "cohort", "seed", "split", "environment", "support_budget", "horizon")
    for row in rows:
        indexed.setdefault(tuple(str(row[k]) for k in fields), {})[row["method"]] = float(
            row["nmse"]
        )
    groups = defaultdict(list)
    for key, methods in indexed.items():
        for adapted, frozen in (("maml", "maml_frozen"), ("finetune", "frozen")):
            record = dict(zip(fields, key, strict=True))
            group = (
                record["condition"],
                record["cohort"],
                record["seed"],
                record["split"],
                record["support_budget"],
                record["horizon"],
                adapted,
            )
            groups[group].append(methods[adapted] > methods[frozen])
    names = ("condition", "cohort", "seed", "split", "support_budget", "horizon", "method")
    return [
        {
            **dict(zip(names, key, strict=True)),
            "harmed_environments": sum(values),
            "environments": len(values),
        }
        for key, values in groups.items()
    ]


def tails(details):
    groups = defaultdict(list)
    for row in details:
        for split in (row["split"], "all_environments"):
            groups[
                (row["condition"], str(row["seed"]), split, row["method"], row["horizon"])
            ].extend(row["episode_errors"])
    fields = ("condition", "seed", "split", "method", "horizon")
    return [
        {**dict(zip(fields, key, strict=True)), **describe_errors(values, 1.0)}
        for key, values in groups.items()
    ]


def paired_changes(means):
    fields = ("cohort", "seed", "split", "method", "support_budget", "horizon")
    lookup = {(r["condition"], tuple(r[k] for k in fields)): r["nmse"] for r in means}
    rows = []
    for before, after in itertools.pairwise(CONDITIONS):
        for row in means:
            if row["condition"] != before or row["method"] not in ("maml", "finetune"):
                continue
            key = tuple(row[k] for k in fields)
            previous, current = row["nmse"], lookup[after, key]
            rows.append(
                {
                    "contrast": f"{before}_to_{after}",
                    **dict(zip(fields, key, strict=True)),
                    "before_nmse": previous,
                    "after_nmse": current,
                    "difference": current - previous,
                    "relative_change_percent": 100 * (current / previous - 1),
                }
            )
    return rows


def figures(summary, output):
    def values(condition, cohort, split, method, horizon):
        rows = [
            r
            for r in summary
            if r["condition"] == condition
            and r["cohort"] == cohort
            and r["split"] == split
            and r["method"] == method
            and r["horizon"] == str(horizon)
            and r["support_budget"] == "100"
        ]
        assert len(rows) == 1
        return rows[0]["mean"], rows[0]["sd"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for column, (split, title) in enumerate(zip(SPLITS, TITLES, strict=True)):
        for row, (cohort, horizon) in enumerate((("primary", 10), ("long_rollout", 100))):
            ax = axes[row, column]
            for method, label in (("finetune", "Pooled + fine-tune"), ("maml", "MAML")):
                scores = np.asarray([values(c, cohort, split, method, horizon) for c in CONDITIONS])
                ax.errorbar(
                    range(4), scores[:, 0], yerr=scores[:, 1], marker="o", capsize=3, label=label
                )
            ax.set_xticks(range(4), LABELS, rotation=15, ha="right", fontsize=8)
            ax.grid(alpha=0.2)
            ax.set_title(title if row == 0 else "100-step matched-episode diagnostic", fontsize=10)
            if column == 0:
                ax.set_ylabel(f"Horizon {horizon} normalized state MSE")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle(
        "Controlled alignment ladder, budget 100: mean +/- training-seed SD\nTop: 40 query starts/environment; bottom: 8 common starts/environment"
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"alignment_comparison.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    horizons = [1, 5, 10, 20, 50, 100]
    for ax, split, title in zip(axes, SPLITS, TITLES, strict=True):
        for condition, label in zip(CONDITIONS, LABELS, strict=True):
            ax.plot(
                horizons,
                [values(condition, "long_rollout", split, "maml", h)[0] for h in horizons],
                marker="o",
                label=f"MAML: {label}",
            )
        ax.plot(
            horizons,
            [values("h10", "long_rollout", split, "finetune", h)[0] for h in horizons],
            color="black",
            linestyle="--",
            label="Pooled + fine-tune (H10)",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Prediction horizon")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Normalized state MSE")
    axes[-1].legend(fontsize=7)
    fig.suptitle("Common-start long rollouts, budget 100: descriptive means over three seeds")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"long_rollout_curves.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {args.output}")
    args.output.mkdir(parents=True)
    rows, details, checkpoints, inputs, configs, losses = [], [], {}, [], {}, {}
    manifests = []
    for condition in CONDITIONS:
        source = args.runs / f"cartpole_alignment_{condition}"
        provenance = read_json(source / "provenance.json")
        assert provenance["status"] == "completed" and not provenance["git_dirty"]
        assert provenance["config"]["training"]["seeds"] == [0, 1, 2]
        configs[condition] = provenance["config"]
        manifests.append(provenance["data_manifest"])
        selection = read_json(source / "adaptation_selection.json")
        for methods in selection.values():
            for method, record in methods.items():
                fixed = configs[condition]["evaluation"]["fixed_adaptation"][method]
                assert record["selection_mode"] == "fixed_prior_validation_choice"
                assert record["selected"]["learning_rate"] == fixed["learning_rate"]
                assert record["selected"]["steps"] == fixed["steps"]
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
        check_lookup = {
            tuple(str(r[k]) for k in ("seed", "split", "environment", "method", "horizon")): r
            for r in rows
            if r["condition"] == condition and r["cohort"] == "long_rollout"
        }
        for item in recorded:
            key = tuple(str(item[k]) for k in ("seed", "split", "environment", "method", "horizon"))
            stats = describe_errors(item["episode_errors"], 1.0)
            assert all(float(check_lookup[key][k]) == value for k, value in stats.items())
        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path, destination / path.name)
                inputs.append({"condition": condition, "path": path.name, "sha256": sha256(path)})
        for seed in (0, 1, 2):
            (destination / f"seed_{seed}").mkdir()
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
                shutil.copy2(log, destination / f"seed_{seed}" / log.name)
    expected_diffs = [
        ["checkpoint_selection.horizon", "experiment"],
        ["experiment", "training.support_size"],
        ["experiment", "training.inner_lr", "training.inner_steps"],
    ]
    assert all(manifest == manifests[0] for manifest in manifests)
    for index, (before, after) in enumerate(itertools.pairwise(CONDITIONS)):
        assert differences(configs[before], configs[after]) == expected_diffs[index]
    for seed in (0, 1, 2):
        for method in ("pretrained", "maml"):
            assert (
                checkpoints[f"h1/{seed}/{method}"]["final_state_sha256"]
                == checkpoints[f"h10/{seed}/{method}"]["final_state_sha256"]
            )
            assert losses["h1", seed, method] == losses["h10", seed, method]
        assert (
            len({checkpoints[f"{c}/{seed}/pretrained"]["final_state_sha256"] for c in CONDITIONS})
            == 1
        )
        assert (
            len(
                {
                    checkpoints[f"{c}/{seed}/pretrained"]["selected_state_sha256"]
                    for c in CONDITIONS[1:]
                }
            )
            == 1
        )
    means, summary = seed_summaries(rows)
    write_csv(args.output / "seed_means.csv", means)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "harm_counts.csv", harm_counts(rows))
    write_csv(args.output / "episode_tail_statistics.csv", tails(details))
    write_csv(args.output / "paired_changes.csv", paired_changes(means))
    figures(summary, args.output)
    verification = {
        "analysis_script_sha256": sha256(Path(__file__)),
        "inputs": inputs,
        "checkpoints": checkpoints,
        "checks": {
            "h1_h10_final_training_states_and_losses_identical": True,
            "pooled_training_states_identical_across_all_conditions": True,
            "pooled_h10_selected_models_identical": True,
            "only_predeclared_config_differences": True,
            "episode_statistics_recomputed_without_discarding_failures": True,
            "all_source_runs_clean_and_completed": True,
            "identical_data_manifests_and_fixed_evaluation_adaptation": True,
        },
        "primary_rows": 6912,
        "long_rollout_rows": 3456,
        "nonfinite_episode_predictions": sum(
            not np.isfinite(v) for r in details for v in r["episode_errors"]
        ),
        "interpretation": "Descriptive seed variability on fixed development environments; no general or asymptotic stability claim.",
    }
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8", newline="\n"
    )
    print(f"Archived {len(rows)} primary/long-rollout rows across four conditions to {args.output}")


if __name__ == "__main__":
    main()
