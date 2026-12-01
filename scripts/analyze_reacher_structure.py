"""Audit complete comparisons and export descriptive paired summaries and figures."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(role):
    root = Path(f"results/reacher_structured_v1/{role}_diagnostics")
    output = Path(f"outputs/reacher_structured_v1/{role}_diagnostics")
    data_root = Path(
        "data/reacher_structured_v1/test"
        if role == "test"
        else "data/reacher_revalidation_v1/validation"
    )
    meta = json.loads((root / "provenance.json").read_text())
    assert meta["status"] == "completed"
    training_audits = []
    for seed in range(3):
        directory = Path(f"outputs/reacher_structured_v1/training/seed_{seed}")
        metadata = json.loads((directory / "metadata.json").read_text())
        previous = json.loads(
            Path(f"outputs/reacher_budget_v1/training/seed_{seed}/metadata.json").read_text()
        )
        for method in ("maml", "pretrained"):
            log = [
                json.loads(line)
                for line in (directory / f"{method}_training.jsonl").read_text().splitlines()
            ]
            assert len(log) == 30 and log[-1]["iteration"] == 1500
            best = min(log, key=lambda r: r["validation_post_adaptation_nmse"])
            assert best["iteration"] == metadata[method]["best_iteration"]
            assert best["validation_post_adaptation_nmse"] == metadata[method]["validation_score"]
            for field in ("sample_stream_sha256", "outer_target_terms", "source_transition_draws"):
                assert metadata[method][field] == previous[method][field]
            training_audits.append(
                {
                    "seed": seed,
                    "method": method,
                    "selected_iteration": best["iteration"],
                    "sample_stream_matched": True,
                    "completed_updates": 1500,
                }
            )
    for base, items in (
        (Path("."), meta["input_hashes"]),
        (output, meta["output_hashes"]),
        (data_root, meta["data_hashes"]),
    ):
        for path, digest in items.items():
            assert hashlib.sha256((base / path).read_bytes()).hexdigest() == digest, path
    std = torch.load("outputs/reacher_budget_v1/training/seed_0/maml.pt", weights_only=True)[
        "state_dict"
    ]["state_std"].numpy()
    targets = {}
    episode_seeds = set()
    for collection in range(3):
        folder = data_root / f"collection_{collection}"
        manifest = json.loads((folder / "manifest_reacher.json").read_text())
        for task in manifest["files"]:
            assert not episode_seeds.intersection(task["episode_seeds"])
            episode_seeds.update(task["episode_seeds"])
            with np.load(folder / task["path"], allow_pickle=False) as arrays:
                targets[str(collection), task["id"]] = arrays["states"][4:, 1:]
    if role == "test":
        for path in Path("data").rglob("manifest_reacher.json"):
            if data_root not in path.parents:
                prior = json.loads(path.read_text())
                prior_seeds = {s for task in prior["files"] for s in task["episode_seeds"]}
                assert not episode_seeds.intersection(prior_seeds), path
    fields = (
        "seed",
        "collection",
        "environment",
        "group",
        "budget",
        "method",
        "adaptation",
        "mode",
    )
    raw_rows = records(root / "metrics.csv.gz")
    rows = {tuple(r[k] for k in fields): r for r in raw_rows}
    cells, curves = defaultdict(list), defaultdict(list)
    reconstructed, max_defect = 0, 0.0
    for seed in range(3):
        identities = records(output / f"seed_{seed}_trace_index.csv")
        with np.load(output / f"seed_{seed}_traces.npz", allow_pickle=False) as arrays:
            for identity, terms, predictions in zip(
                identities, arrays["terms"], arrays["predictions"], strict=True
            ):
                original = rows[tuple(identity[k] for k in fields)]
                target = targets[identity["collection"], identity["environment"]]
                nmse = (((predictions - target) / std) ** 2).mean(-1)
                np.testing.assert_allclose(nmse, terms[..., 0], rtol=2e-6, atol=1e-7)
                assert float(original["h100_nmse"]) == float(terms[:, -1, 0].mean())
                assert float(original["teacher_nmse"]) == float(terms[..., 1].mean())
                assert float(original["h100_velocity_nmse"]) == float(terms[:, -1, 3].mean())
                if identity["mode"] == "angular_increment":
                    defect = np.abs((predictions[..., :4].reshape(8, 100, 2, 2) ** 2).sum(-1) - 1)
                    max_defect = max(max_defect, float(defect.max()))
                    assert defect.max() < 2e-6
                key = tuple(identity[k] for k in fields if k != "environment")
                cells[key].extend(terms[:, -1, 0].astype(float).tolist())
                curvekey = tuple(
                    identity[k] for k in ("seed", "group", "budget", "method", "adaptation", "mode")
                )
                curves[curvekey].append(terms[..., 0].mean(0))
                reconstructed += 1
    for row in records(root / "seed_collection_summary.csv"):
        key = tuple(row[k] for k in fields if k != "environment")
        assert np.isclose(float(row["h100_nmse"]), np.mean(cells[key]), rtol=1e-7)
        assert float(row["h100_p95"]) == float(np.quantile(cells[key], 0.95))
    summary = records(root / "summary.csv")
    lookup = {
        tuple(r[k] for k in ("group", "budget", "method", "adaptation", "mode", "metric")): r
        for r in summary
    }

    def values(group, budget, method, mode, metric, adaptation="selected"):
        r = lookup[group, str(budget), method, adaptation, mode, metric]
        return np.array([float(r[f"seed_{seed}"]) for seed in range(3)])

    contrasts = []
    for group in ("single", "composition", "ood"):
        for budget in (20, 100):
            for metric in (
                "h100_nmse",
                "h100_p95",
                "teacher_nmse",
                "h100_velocity_nmse",
                "h100_angle_mse",
            ):
                comparisons = [
                    (
                        "structured_maml_vs_raw_maml",
                        ("maml", "angular_increment", "selected"),
                        ("maml", "raw", "selected"),
                    ),
                    (
                        "structured_maml_vs_projected_maml",
                        ("maml", "angular_increment", "selected"),
                        ("maml", "recursive_projection", "selected"),
                    ),
                    (
                        "structured_maml_vs_structured_finetune",
                        ("maml", "angular_increment", "selected"),
                        ("finetune", "angular_increment", "selected"),
                    ),
                    (
                        "structured_maml_vs_projected_finetune",
                        ("maml", "angular_increment", "selected"),
                        ("finetune", "recursive_projection", "selected"),
                    ),
                    (
                        "structured_maml_adaptation_vs_frozen",
                        ("maml", "angular_increment", "selected"),
                        ("maml", "angular_increment", "frozen"),
                    ),
                    (
                        "structured_finetune_adaptation_vs_frozen",
                        ("finetune", "angular_increment", "selected"),
                        ("finetune", "angular_increment", "frozen"),
                    ),
                    (
                        "structured_maml_historical_vs_raw_maml",
                        ("maml", "angular_increment", "historical"),
                        ("maml", "raw", "selected"),
                    ),
                ]
                for label, a, b in comparisons:
                    x = values(group, budget, a[0], a[1], metric, a[2])
                    y = values(group, budget, b[0], b[1], metric, b[2])
                    contrasts.append(
                        {
                            "group": group,
                            "budget": budget,
                            "metric": metric,
                            "contrast": label,
                            "numerator_mean": float(x.mean()),
                            "denominator_mean": float(y.mean()),
                            "ratio": float(x.mean() / y.mean()),
                            "improved_seeds": int((x < y).sum()),
                            "paired_difference_mean": float((x - y).mean()),
                            "paired_difference_sd": float((x - y).std(ddof=1)),
                        }
                    )
    with (root / "paired_contrasts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    styles = [
        ("maml", "raw", "MAML: original", "#b7a7bd", ":"),
        ("maml", "recursive_projection", "MAML: projected", "#9675a8", "--"),
        ("maml", "angular_increment", "MAML: angular increments", "#623178", "-"),
        ("finetune", "angular_increment", "Fine-tuning: angular increments", "#b18b24", "-"),
    ]
    for row, budget in enumerate((20, 100)):
        for col, group in enumerate(("single", "composition", "ood")):
            ax = axes[row, col]
            for method, mode, label, color, linestyle in styles:
                data = np.stack(
                    [
                        np.mean(
                            curves[str(seed), group, str(budget), method, "selected", mode], axis=0
                        )
                        for seed in range(3)
                    ]
                )
                mean, sd = data.mean(0), data.std(0, ddof=1)
                ax.plot(np.arange(1, 101), mean, color=color, linestyle=linestyle, label=label)
                if mode == "angular_increment":
                    ax.fill_between(
                        np.arange(1, 101), mean - sd, mean + sd, alpha=0.10, color=color
                    )
            ax.set_title(f"{group.replace('ood', 'Out-of-range').capitalize()}, K={budget}")
            ax.set_ylabel("State NMSE")
            ax.set_xlabel("Open-loop horizon")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, fontsize=9)
    fig.suptitle(
        f"Reacher {role}: angular geometry and few-shot adaptation\nThree training seeds; bands are descriptive seed SD",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(figs / "rollouts.png", dpi=180)
    fig.savefig(figs / "rollouts.pdf")
    plt.close(fig)
    audit = {
        "status": "passed",
        "scope": role,
        "records_reconstructed": reconstructed,
        "max_structured_circle_defect": max_defect,
        "cell_p95_reconstructed": True,
        "nmse_reconstructed_from_predictions_and_query_targets": True,
        "all_input_trace_and_data_hashes_verified": True,
        "report_and_slides_unchanged": True,
        "training_audits": training_audits,
        "unique_episode_streams": len(episode_seeds),
        "historical_episode_stream_audit": "passed"
        if role == "test"
        else "not_applicable_reused_validation",
    }
    (root / "independent_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(audit))
    for item in contrasts:
        if item["group"] == "ood" and item["metric"] in ("h100_nmse", "h100_p95"):
            print(json.dumps(item))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("validation", "test"))
    run(parser.parse_args().role)
