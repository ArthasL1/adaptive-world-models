"""Validation-only intervention on angular geometry with historical replay checks."""

import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt
from .cli import provenance
from .data import file_hash
from .evaluation import support_batch
from .reacher_budget import load_tasks
from .reacher_revalidation import grouped, read_gzip, tree_hashes, write_gzip
from .replication import write_csv
from .revalidation import code_hashes, save_json
from .training import load_models, state_hash

MODES = ("raw", "output_projection", "recursive_projection")
TRACE_METRICS = ("nmse", "teacher", "angle_mse", "velocity_nmse", "circle_defect")
SUMMARY_METRICS = (
    "teacher_nmse",
    "rollout_auc",
    "h1_nmse",
    "h10_nmse",
    "h50_nmse",
    "h100_nmse",
    "h100_p95",
    "h100_max",
    "h100_angle_mse",
    "h100_velocity_nmse",
    "h100_circle_defect",
    "mean_circle_defect",
)


def project_angles(states, epsilon=1e-8):
    """Project two physical angle pairs without changing either velocity."""
    pairs = states[..., :4].reshape(*states.shape[:-1], 2, 2)
    norms = torch.linalg.vector_norm(pairs, dim=-1, keepdim=True)
    fallback = torch.zeros_like(pairs)
    fallback[..., 0] = 1
    pairs = torch.where(norms > epsilon, pairs / norms.clamp_min(epsilon), fallback)
    return torch.cat((pairs.flatten(-2), states[..., 4:]), -1)


def circle_defect(states):
    pairs = states[..., :4].reshape(*states.shape[:-1], 2, 2)
    return (pairs.square().sum(-1) - 1).abs().mean(-1)


def angle_error(predictions, targets):
    p = predictions[..., :4].reshape(*predictions.shape[:-1], 2, 2)
    t = targets[..., :4].reshape(*targets.shape[:-1], 2, 2)
    cross = t[..., 0] * p[..., 1] - t[..., 1] * p[..., 0]
    dot = (t * p).sum(-1)
    return torch.atan2(cross, dot).square().mean(-1)


@torch.no_grad()
def prediction_views(model, parameters, states, actions, epsilon=1e-8):
    """Run raw and projected feedback independently; never feed query truth back."""
    raw, projected = states[:, 0].clone(), states[:, 0].clone()
    predictions = {m: [] for m in MODES}
    teachers = {m: [] for m in MODES}
    fallbacks = {m: 0 for m in MODES}
    for step in range(actions.shape[1]):
        teacher = functional_call(model, parameters, (states[:, step], actions[:, step]))
        raw = functional_call(model, parameters, (raw, actions[:, step]))
        projected_raw = functional_call(model, parameters, (projected, actions[:, step]))
        projected = project_angles(projected_raw, epsilon)
        values = (raw, project_angles(raw, epsilon), projected)
        for mode, prediction in zip(MODES, values, strict=True):
            predictions[mode].append(prediction)
            teachers[mode].append(teacher if mode == "raw" else project_angles(teacher, epsilon))
        for mode, value in (("output_projection", raw), ("recursive_projection", projected_raw)):
            norm = torch.linalg.vector_norm(value[..., :4].reshape(-1, 2, 2), dim=-1)
            fallbacks[mode] += int((norm <= epsilon).sum())
    target = states[:, 1:]
    result = {}
    for mode in MODES:
        prediction = torch.stack(predictions[mode], 1)
        teacher = torch.stack(teachers[mode], 1)
        values = {
            "states": prediction.cpu().numpy(),
            "nmse": ((prediction - target) / model.state_std).square().mean(-1).cpu().numpy(),
            "teacher": ((teacher - target) / model.state_std).square().mean(-1).cpu().numpy(),
            "angle_mse": angle_error(prediction, target).cpu().numpy(),
            "velocity_nmse": ((prediction[..., 4:] - target[..., 4:]) / model.state_std[4:])
            .square()
            .mean(-1)
            .cpu()
            .numpy(),
            "circle_defect": circle_defect(prediction).cpu().numpy(),
            "fallbacks": fallbacks[mode],
        }
        if not all(np.isfinite(v).all() for v in values.values()):
            raise FloatingPointError(f"Nonfinite geometry intervention: {mode}")
        assert np.array_equal(values["nmse"][:, 0], values["teacher"][:, 0])
        result[mode] = values
    assert np.array_equal(
        result["output_projection"]["states"][:, 0], result["recursive_projection"]["states"][:, 0]
    )
    assert np.array_equal(
        result["raw"]["states"][..., 4:], result["output_projection"]["states"][..., 4:]
    )
    return result


def summarize(rows):
    cell_fields = ("seed", "collection", "group", "budget", "method", "adaptation", "mode")
    cells = []
    for key, values in grouped(rows, cell_fields).items():
        endpoints = [r[f"episode_h100_{e}"] for r in values for e in range(8)]
        cells.append(
            {
                **dict(zip(cell_fields, key, strict=True)),
                **{
                    m: float(np.mean([r[m] for r in values]))
                    for m in SUMMARY_METRICS
                    if m not in ("h100_p95", "h100_max")
                },
                "h100_p95": float(np.quantile(endpoints, 0.95)),
                "h100_max": float(np.max(endpoints)),
            }
        )
    seed_fields = tuple(k for k in cell_fields if k != "collection")
    seeds = [
        {
            **dict(zip(seed_fields, key, strict=True)),
            **{m: float(np.mean([r[m] for r in values])) for m in SUMMARY_METRICS},
        }
        for key, values in grouped(cells, seed_fields).items()
    ]
    final_fields = tuple(k for k in seed_fields if k != "seed")
    summary = [
        {
            **dict(zip(final_fields, key, strict=True)),
            "metric": metric,
            "mean": float(np.mean([r[metric] for r in values])),
            "sd": float(np.std([r[metric] for r in values], ddof=1)) if len(values) > 1 else 0.0,
            **{f"seed_{r['seed']}": r[metric] for r in values},
        }
        for key, values in grouped(seeds, final_fields).items()
        for metric in SUMMARY_METRICS
    ]
    return cells, seeds, summary


def gate(cells, config, smoke):
    rules = config["training_gate"]
    outcomes = []
    for budget in config["budgets"]:
        rows = [
            r
            for r in cells
            if r["method"] == rules["method"]
            and r["adaptation"] == "selected"
            and r["budget"] == budget
        ]

        def average(group, mode, metric, source_rows=rows, **filters):
            matched = [
                r[metric]
                for r in source_rows
                if r["group"] == group
                and r["mode"] == mode
                and all(r[k] == v for k, v in filters.items())
            ]
            return float(np.mean(matched))

        def ratio(group, metric, **filters):
            return average(group, "recursive_projection", metric, **filters) / average(
                group, "raw", metric, **filters
            )

        mean_ratio, tail_ratio = ratio("ood", "h100_nmse"), ratio("ood", "h100_p95")
        improved_seeds = sum(
            ratio("ood", "h100_nmse", seed=s) < 1 for s in sorted({r["seed"] for r in rows})
        )
        improved_collections = sum(
            ratio("ood", "h100_nmse", collection=c) < 1
            for c in sorted({r["collection"] for r in rows})
        )
        worst_ratio = max(
            ratio(g, m) for g in ("single", "composition", "ood") for m in ("h100_nmse", "h100_p95")
        )
        velocity_ratio = average("ood", "recursive_projection", "h100_velocity_nmse") / average(
            "ood", "output_projection", "h100_velocity_nmse"
        )
        checks = {
            "mean_reduction": mean_ratio <= 1 - rules["minimum_h100_mean_reduction"],
            "p95_not_worse": tail_ratio <= rules["maximum_h100_p95_ratio"],
            "seed_agreement": improved_seeds >= rules["minimum_improved_seeds"],
            "collection_agreement": improved_collections >= rules["minimum_improved_collections"],
            "group_harm_guard": worst_ratio <= rules["maximum_any_group_mean_or_p95_ratio"],
            "feedback_velocity_benefit": velocity_ratio
            <= 1 - rules["minimum_recursive_velocity_reduction_vs_output_projection"],
        }
        outcomes.append(
            {
                "budget": budget,
                "mean_ratio": mean_ratio,
                "p95_ratio": tail_ratio,
                "improved_seeds": improved_seeds,
                "improved_collections": improved_collections,
                "worst_group_metric_ratio": worst_ratio,
                "velocity_ratio_vs_output_projection": velocity_ratio,
                "checks": checks,
                "pass": all(checks.values()) and not smoke,
            }
        )
    return {
        "smoke": smoke,
        "scope": "validation_only",
        "budgets": outcomes,
        "proceed_to_structured_training_pilot": any(r["pass"] for r in outcomes),
        "interpretation": rules["interpretation"],
    }


def historical_inputs(config):
    seal_path = Path(config["reference_selection"])
    seal = json.loads(seal_path.read_text())
    hashes = {str(seal_path): file_hash(seal_path)}
    for path, expected in seal["historical_lock"]["validation_data"].items():
        assert file_hash(Path(path)) == expected, path
        hashes[path] = expected
    for seed in config["seeds"]:
        for method in ("maml", "pretrained", "random_init"):
            relative = f"seed_{seed}/{method}.pt"
            path = Path(config["checkpoints"]) / relative
            expected = seal["training_hashes"][relative]
            assert file_hash(path) == expected, str(path)
            hashes[path.as_posix()] = expected
    for path in Path("paper").rglob("*"):
        if path.is_file():
            hashes[path.as_posix()] = file_hash(path)
    for filename in ("CSCI5150_Few_Shot_Dynamics_Adaptation_v21.pptx", "speaker_script_v21.md"):
        path = Path("presentation") / filename
        hashes[path.as_posix()] = file_hash(path)
    metric_path = seal_path.parent / "metrics.csv.gz"
    assert file_hash(metric_path) == seal["archive_hashes"]["metrics.csv.gz"]
    hashes[metric_path.as_posix()] = file_hash(metric_path)
    reference = {}
    fields = ("seed", "collection", "environment", "budget", "method", "candidate")
    for row in read_gzip(metric_path):
        if row["arm"] == config["source_arm"]:
            reference[tuple(str(row[k]) for k in fields)] = row
    return seal, hashes, reference


def run(config, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    name = config["experiment"] + ("_smoke" if smoke else "")
    output, archive = Path("outputs") / name, Path("results") / name
    output.mkdir(parents=True, exist_ok=False)
    archive.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    seal, input_hashes, reference = historical_inputs(config)
    historical = json.loads(Path(config["reference_protocol"]).read_text())
    datasets = [
        load_tasks(Path(config["validation_data"]) / f"collection_{c}")
        for c in range(1 if smoke else 3)
    ]
    for data in datasets:
        assert [t["id"] for t in data] == [t["id"] for t in historical["validation_tasks"]]
    metadata = provenance(config, {}, torch.device("cpu"))
    metadata.update(
        smoke=smoke,
        scope="validation_only",
        code_hashes=code_hashes(),
        input_hashes=input_hashes,
        report_and_slides_unchanged=True,
    )
    save_json(archive / "protocol.json", config)
    rows, supports, replayed = [], [], 0
    for seed in config["seeds"][: 1 if smoke else 3]:
        models = load_models(
            Path(config["checkpoints"]) / f"seed_{seed}",
            {"model": {"width": 64}},
            torch.device("cpu"),
        )
        before = {m: state_hash(v.state_dict()) for m, v in models.items()}
        traces, predictions, trace_ids = [], [], []
        for collection, tasks in enumerate(datasets):
            for index, task in enumerate(tasks):
                for budget in config["budgets"]:
                    sample_seed = (
                        historical["validation_support_seed"] + collection * 1000000 + index * 1000
                    )
                    batch = support_batch(task, 4, budget, sample_seed)
                    assert all(
                        torch.equal(a, b[:20])
                        for a, b in zip(
                            support_batch(task, 4, 20, sample_seed),
                            support_batch(task, 4, 100, sample_seed),
                            strict=True,
                        )
                    )
                    supports.append(
                        {
                            "seed": seed,
                            "collection": collection,
                            "environment": task["id"],
                            "budget": budget,
                            "sample_seed": sample_seed,
                            "sha256": hashlib.sha256(
                                b"".join(x.numpy().tobytes() for x in batch)
                            ).hexdigest(),
                        }
                    )
                    for method in ("maml", "finetune"):
                        model = models["maml" if method == "maml" else "pretrained"]
                        selected = seal["choices"][config["source_arm"]][f"{method}_k{budget}"]
                        for adaptation in config["adaptation_modes"]:
                            if time.monotonic() - started > config["timeout_seconds"]:
                                raise TimeoutError(
                                    "Geometry validation exceeded its declared timeout"
                                )
                            parameters = (
                                OrderedDict(model.named_parameters())
                                if adaptation == "frozen"
                                else adapt(
                                    model, batch, selected["learning_rate"], selected["steps"]
                                )
                            )
                            outcomes = prediction_views(
                                model,
                                parameters,
                                task["states"][4:],
                                task["actions"][4:],
                                config["projection_epsilon"],
                            )
                            for mode, values in outcomes.items():
                                identity = {
                                    "seed": seed,
                                    "collection": collection,
                                    "environment": task["id"],
                                    "group": historical["validation_tasks"][index]["group"],
                                    "budget": budget,
                                    "method": method,
                                    "adaptation": adaptation,
                                    "mode": mode,
                                }
                                row = {
                                    **identity,
                                    "teacher_nmse": float(values["teacher"].mean()),
                                    "rollout_auc": float(values["nmse"].mean()),
                                    **{
                                        f"h{h}_nmse": float(values["nmse"][:, h - 1].mean())
                                        for h in (1, 10, 50, 100)
                                    },
                                    **{
                                        f"episode_h100_{e}": float(values["nmse"][e, -1])
                                        for e in range(8)
                                    },
                                    **{
                                        f"h100_{m}": float(values[m][:, -1].mean())
                                        for m in ("angle_mse", "velocity_nmse", "circle_defect")
                                    },
                                    "mean_circle_defect": float(values["circle_defect"].mean()),
                                    "projection_fallbacks": values["fallbacks"],
                                }
                                if mode == "raw":
                                    candidate = (
                                        "zero" if adaptation == "frozen" else selected["candidate"]
                                    )
                                    key = tuple(
                                        str(v)
                                        for v in (
                                            seed,
                                            collection,
                                            task["id"],
                                            budget,
                                            method,
                                            candidate,
                                        )
                                    )
                                    old = reference[key]
                                    for metric in (
                                        "teacher_nmse",
                                        "rollout_auc",
                                        "h1_nmse",
                                        "h10_nmse",
                                        "h50_nmse",
                                        "h100_nmse",
                                        *(f"episode_h100_{e}" for e in range(8)),
                                    ):
                                        assert row[metric] == float(old[metric]), (
                                            key,
                                            metric,
                                            row[metric],
                                            old[metric],
                                        )
                                    replayed += 1
                                rows.append(row)
                                traces.append(np.stack([values[m] for m in TRACE_METRICS], -1))
                                predictions.append(values["states"])
                                trace_ids.append(identity)
            print(f"Completed geometry validation seed={seed} collection={collection}", flush=True)
        assert before == {m: state_hash(v.state_dict()) for m, v in models.items()}
        np.savez_compressed(
            output / f"seed_{seed}_traces.npz",
            terms=np.stack(traces),
            predictions=np.stack(predictions),
        )
        write_csv(output / f"seed_{seed}_trace_index.csv", trace_ids)
    for values in grouped(supports, ("collection", "environment", "budget")).values():
        assert len({r["sha256"] for r in values}) == 1
    cells, seeds, summary = summarize(rows)
    write_gzip(archive / "metrics.csv.gz", rows)
    for name, values in (
        ("support_samples", supports),
        ("seed_collection_summary", cells),
        ("seed_summary", seeds),
        ("summary", summary),
    ):
        write_csv(archive / f"{name}.csv", values)
    decision = gate(cells, config, smoke)
    save_json(archive / "gate.json", decision)
    assert all(file_hash(Path(path)) == digest for path, digest in input_hashes.items())
    metadata.update(
        status="completed",
        elapsed_seconds=time.monotonic() - started,
        records=len(rows),
        exact_historical_records_replayed=replayed,
        projection_fallbacks=sum(r["projection_fallbacks"] for r in rows),
        output_hashes=tree_hashes(output),
        interpretation="Descriptive paired validation intervention; not a fresh final test or evidence of a novel algorithm.",
    )
    save_json(archive / "provenance.json", metadata)
    save_json(archive / "archive_hashes.json", tree_hashes(archive))
    print(
        json.dumps(
            {
                "status": "completed",
                "seconds": metadata["elapsed_seconds"],
                "records": len(rows),
                "gate": decision,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/reacher_geometry.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.smoke)


if __name__ == "__main__":
    main()
