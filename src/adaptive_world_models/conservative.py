"""Sealed validation and fresh-task testing of endpoint displacement shrinkage."""

import argparse
import copy
import csv
import hashlib
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .config import config_hash, load_config
from .data import collect, file_hash
from .diversity import historical_audit
from .evaluation import support_batch
from .replication import (
    COMPONENTS,
    TERMS,
    checkpoint_lock,
    pinned_json,
    prediction_trace,
    streams,
    trace_summary,
    verify_dataset_identity,
    write_csv,
)
from .revalidation import code_hashes, save_json
from .training import load_models, state_hash

METHODS = ("maml", "finetune")
METRICS = (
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


def groups(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in fields)].append(row)
    return result


def summarize(rows):
    result = {key: float(np.mean([float(r[key]) for r in rows])) for key in METRICS}
    errors = np.array([float(r[f"episode_h100_{i}"]) for r in rows for i in range(8)])
    result.update(
        h100_p95=float(np.quantile(errors, 0.95)),
        h100_max=float(errors.max()),
        h100_exceedance_fraction=float(np.mean(errors > 1)),
    )
    return result


def summarize_cells(rows):
    fields = ("seed", "collection", "split", "budget", "method", "variant", "strength")
    return [
        {**dict(zip(fields, key, strict=True)), **summarize(items)}
        for key, items in groups(rows, fields).items()
    ]


def shrink_parameters(initial, adapted, strength):
    """Scale the full update displacement, with exact zero/full endpoints.

    This is a relative endpoint restriction, not gradient clipping, a smaller
    inner learning rate, or a shared absolute norm radius across models.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Displacement fraction must lie in [0, 1]")
    if list(initial) != list(adapted):
        raise ValueError("Parameter identities differ")
    if strength == 0:
        return OrderedDict((name, value.detach().clone()) for name, value in initial.items())
    if strength == 1:
        return OrderedDict((name, value.detach().clone()) for name, value in adapted.items())
    return OrderedDict(
        (name, (value + strength * (adapted[name] - value)).detach())
        for name, value in initial.items()
    )


def displacement_norm(initial, parameters):
    return float(
        torch.sqrt(
            sum((parameters[k].double() - v.double()).square().sum() for k, v in initial.items())
        )
    )


def choose_strength(rows, strengths):
    """One fraction per method/K, shared across seeds and every test task.

    Equal weight for the three validation groups. Normalize the group means
    and p95 by their full-update comparator. Reject a candidate if any group's
    mean cell maximum exceeds full adaptation. Ties favor less displacement.
    """
    if not rows or any(not r["split"].startswith("validation_") for r in rows):
        raise ValueError("Only validation rows can select a strength")
    expected = {"validation_single", "validation_composition", "validation_ood"}
    if {r["split"] for r in rows} != expected:
        raise ValueError("Unexpected validation groups")
    identities = defaultdict(set)
    for row in rows:
        key = (row["method"], row["budget"], float(row["strength"]))
        identity = tuple(row[k] for k in ("seed", "collection", "split", "environment"))
        if identity in identities[key]:
            raise ValueError("Duplicate validation outcome")
        identities[key].add(identity)
    for (method, budget, _), values in identities.items():
        for strength in strengths:
            if identities[method, budget, strength] != values:
                raise ValueError("Missing validation tasks or candidates")
    cells = summarize_cells(rows)
    scores, selected = [], {}
    for (method, budget), subset in groups(cells, ("method", "budget")).items():
        reference_keys = None
        candidates = []
        for strength in strengths:
            per_group, eligible = [], True
            for split in sorted(expected):
                matching = [
                    r for r in subset if float(r["strength"]) == strength and r["split"] == split
                ]
                full = [r for r in subset if float(r["strength"]) == 1 and r["split"] == split]
                if not matching or not full:
                    raise ValueError("Missing strength or validation group")
                keys = {(r["seed"], r["collection"]) for r in matching}
                if reference_keys is None:
                    reference_keys = keys
                if keys != reference_keys or len(matching) != len(keys) or len(full) != len(keys):
                    raise ValueError("Unbalanced validation cells")
                means = {
                    m: float(np.mean([float(r[m]) for r in matching]))
                    for m in ("h100_nmse", "h100_p95", "h100_max")
                }
                refs = {m: float(np.mean([float(r[m]) for r in full])) for m in means}
                safe = all(np.isfinite(x) for x in means.values())
                guard = safe and means["h100_max"] <= refs["h100_max"] * (1 + 1e-12)
                eligible &= guard
                score = 0.5 * (
                    means["h100_nmse"] / max(refs["h100_nmse"], 1e-12)
                    + means["h100_p95"] / max(refs["h100_p95"], 1e-12)
                )
                per_group.append(score)
                scores.append(
                    {
                        "method": method,
                        "budget": budget,
                        "strength": strength,
                        "split": split,
                        "score": score,
                        "maximum_guard_passed": int(guard),
                        **means,
                        **{f"full_{k}": v for k, v in refs.items()},
                    }
                )
            score = float(np.mean(per_group))
            if eligible and np.isfinite(score):
                candidates.append((score, strength))
        if not candidates:
            raise FloatingPointError("No finite validation candidate passes the maximum guard")
        score, strength = min(candidates)
        selected[f"{method}:{int(budget)}"] = {"strength": strength, "score": score}
    return selected, scores


def collection_config(protocol, stage, batch, smoke=False):
    original = load_config(protocol["reference_config"])
    targets = copy.deepcopy(protocol[f"{stage}_environments"])
    if smoke:
        historical = json.loads(Path(protocol["boundary_protocol"]).read_text())[
            "test_environments"
        ]
        targets = {
            split.replace("test_", "validation_"): items[:1] for split, items in historical.items()
        }
    return {
        "domain": original["domain"],
        "task": original["task"],
        "data": {
            **original["data"],
            "seed": protocol["smoke_collection_seed"] + batch * 1000000
            if smoke
            else protocol[f"{stage}_collection_seeds"][batch],
            "episodes_per_environment": 12,
            "support_episodes": 4,
        },
        "environments": targets,
    }


def validate_protocol(protocol):
    assert protocol["training_seeds"] == [0, 1, 2]
    assert protocol["budgets"] == [20, 100]
    assert protocol["strengths"] == [0, 0.1, 0.25, 0.5, 0.75, 1]
    assert protocol["adaptation"] == {"learning_rate": 0.1, "steps": 20}
    names, pairs, seeds = set(), set(), set()
    for stage in ("validation", "test"):
        assert set(protocol[f"{stage}_environments"]) == {
            f"{stage}_single",
            f"{stage}_composition",
            f"{stage}_ood",
        }
        for items in protocol[f"{stage}_environments"].values():
            for item in items:
                pair = (item["actuator_scale"], item["damping_addition"])
                if item["id"] in names or pair in pairs or pair[0] <= 0 or pair[1] < 0:
                    raise ValueError("Invalid or overlapping target task")
                names.add(item["id"])
                pairs.add(pair)
        for batch in range(3):
            current = streams(collection_config(protocol, stage, batch))
            if seeds & current:
                raise ValueError("Overlapping episode streams")
            seeds |= current


def tree_hashes(directory):
    return {
        p.relative_to(directory).as_posix(): file_hash(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def verify_selection(seal, protocol, run, data, require_commit=True):
    if seal["smoke"] or seal["protocol_hash"] != config_hash(protocol):
        raise ValueError("Smoke or changed protocol cannot authorize test collection")
    assert seal["checkpoint_lock"] == checkpoint_lock(protocol)
    assert seal["code_hashes"] == code_hashes()
    assert seal["validation_data_hashes"] == tree_hashes(data / "validation")
    assert seal["validation_output_hashes"] == tree_hashes(run / "validation")
    selected, _ = choose_strength(read_csv(run / "validation/metrics.csv"), protocol["strengths"])
    assert seal["selected"] == selected
    if require_commit:
        archived = pinned_json("HEAD", protocol["selection_archive"] + "/selection_seal.json")
        if archived != seal:
            raise ValueError("Selection seal must be committed before test collection")


def evaluate(datasets, protocol, stage, destination, deadline, selected=None, smoke=False):
    original = load_config(protocol["reference_config"])
    all_rows, curves, supports = [], [], {}
    max_gap = 0.0
    for seed in [0] if smoke else protocol["training_seeds"]:
        models = load_models(
            Path(protocol["source_run"]) / f"seed_{seed}", original, torch.device("cpu")
        )
        before = {name: state_hash(model.state_dict()) for name, model in models.items()}
        seed_rows, seed_traces, curve_groups = [], [], defaultdict(list)
        for collection, dataset in enumerate(datasets):
            for index, (split, task) in enumerate(
                (s, t) for s, tasks in dataset.items() for t in tasks
            ):
                for budget in protocol["budgets"]:
                    sample_seed = (
                        protocol[f"{stage}_support_seed"] + collection * 1000000 + index * 1000
                    )
                    batch = support_batch(task, 4, budget, sample_seed)
                    digest = hashlib.sha256(
                        b"".join(t.numpy().tobytes() for t in batch)
                    ).hexdigest()
                    key = (collection, task["id"], budget)
                    if key in supports:
                        assert supports[key]["sha256"] == digest
                    supports[key] = {
                        "collection": collection,
                        "environment": task["id"],
                        "budget": budget,
                        "sample_seed": sample_seed,
                        "sha256": digest,
                    }
                    for method in METHODS:
                        model = models["maml" if method == "maml" else "pretrained"]
                        initial = OrderedDict(model.named_parameters())
                        adapted = adapt(model, batch, **protocol["adaptation"])
                        full_norm = displacement_norm(initial, adapted)
                        variants = (
                            [("candidate", x) for x in protocol["strengths"]]
                            if stage == "validation"
                            else [
                                ("frozen", 0),
                                ("full", 1),
                                ("selected", selected[f"{method}:{budget}"]["strength"]),
                            ]
                        )
                        cache = {}
                        for variant, strength in variants:
                            if time.monotonic() > deadline:
                                raise TimeoutError(
                                    "Conservative adaptation exceeded stage deadline"
                                )
                            parameters = shrink_parameters(initial, adapted, strength)
                            norm = displacement_norm(initial, parameters)
                            assert np.isclose(norm, strength * full_norm, rtol=2e-5, atol=2e-7)
                            if strength not in cache:
                                cache[strength] = prediction_trace(
                                    model, parameters, task["states"][4:], task["actions"][4:]
                                )
                            trace = cache[strength]
                            if not np.isfinite(trace["terms"]).all():
                                raise FloatingPointError(
                                    "Nonfinite trace: retain run and revise explicit failure reporting"
                                )
                            max_gap = max(max_gap, trace["identity_relative_gap"])
                            row = {
                                "condition": "tasks9",
                                "seed": seed,
                                "collection": collection,
                                "split": split,
                                "environment": task["id"],
                                "budget": budget,
                                "method": method,
                                "variant": variant,
                                "strength": strength,
                                "full_displacement_norm": full_norm,
                                "displacement_norm": norm,
                                "support_delta_mse": float(
                                    prediction_loss(model, parameters, batch)
                                ),
                                **trace_summary(trace),
                            }
                            seed_rows.append(row)
                            seed_traces.append(trace["terms"])
                            curve_groups[
                                collection, split, budget, method, variant, strength
                            ].append(trace)
            print(f"Completed {stage} seed={seed} collection={collection}", flush=True)
        for identity, traces in curve_groups.items():
            values = np.mean([t["terms"].mean(0) for t in traces], axis=0)
            components = np.mean([t["components"] for t in traces], axis=0)
            base = dict(
                zip(
                    ("collection", "split", "budget", "method", "variant", "strength"),
                    identity,
                    strict=True,
                )
            )
            for step in range(100):
                curves.append(
                    {
                        "seed": seed,
                        **base,
                        "step": step + 1,
                        **{name: float(values[step, i]) for i, name in enumerate(TERMS)},
                        **{
                            f"{kind}_{name}": float(components[step, i, j])
                            for i, name in enumerate(COMPONENTS)
                            for j, kind in enumerate(("rollout", "teacher"))
                        },
                    }
                )
        np.savez_compressed(destination / f"seed_{seed}_traces.npz", terms=np.stack(seed_traces))
        write_csv(destination / f"seed_{seed}_metrics.csv", seed_rows)
        all_rows.extend(seed_rows)
        assert before == {name: state_hash(model.state_dict()) for name, model in models.items()}
    write_csv(destination / "metrics.csv", all_rows)
    write_csv(destination / "curves.csv", curves)
    write_csv(destination / "support_samples.csv", list(supports.values()))
    return {
        "records": len(all_rows),
        "curves": len(curves),
        "support_sets": len(supports),
        "maximum_identity_relative_gap": max_gap,
        "nonfinite_entries": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole_conservative.json"))
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_conservative_v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cartpole_conservative_v1"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    if args.smoke and args.stage != "validation":
        raise ValueError("Smoke is validation-only and cannot authorize a test")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = provenance(protocol, {}, torch.device("cpu"))
    if meta["git_dirty"] and not args.smoke:
        raise ValueError("Full stages require clean committed execution source")
    before, execution = checkpoint_lock(protocol), code_hashes()
    selected = None
    if args.stage == "test":
        seal = json.loads((args.output / "selection_seal.json").read_text())
        verify_selection(seal, protocol, args.output, args.data)
        selected = seal["selected"]
    configs = [
        collection_config(protocol, args.stage, batch, args.smoke)
        for batch in range(2 if args.smoke else 3)
    ]
    new_streams = set().union(*(streams(c) for c in configs))
    pairs = {
        (t["actuator_scale"], t["damping_addition"])
        for ts in configs[0]["environments"].values()
        for t in ts
    }
    history = historical_audit(new_streams, () if args.smoke else pairs)
    destination, data_root = args.output / args.stage, args.data / args.stage
    destination.mkdir(parents=True, exist_ok=False)
    if data_root.exists():
        raise FileExistsError(data_root)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    meta.update(
        stage=args.stage,
        smoke=args.smoke,
        checkpoint_lock=before,
        code_hashes=execution,
        historical_data=history,
        selected=selected,
        interpretation="Validation-sealed endpoint shrinkage on fresh target parameter pairs and trajectories.",
    )
    save_json(destination / "provenance.json", {**meta, "status": "running"})
    datasets, manifests = [], []
    for batch, config in enumerate(configs):
        if time.monotonic() > deadline:
            raise TimeoutError("Collection exceeded stage deadline")
        directory = data_root / f"collection_{batch}"
        collect(config, directory)
        dataset, manifest = verify_dataset_identity(directory, config)
        datasets.append(dataset)
        manifests.append(manifest)
    collection_seconds = time.monotonic() - started
    input_hashes = tree_hashes(data_root)
    diagnostics = evaluate(
        datasets, protocol, args.stage, destination, deadline, selected, args.smoke
    )
    assert before == checkpoint_lock(protocol) and execution == code_hashes()
    assert input_hashes == tree_hashes(data_root)
    save_json(
        destination / "provenance.json",
        {
            **meta,
            "status": "completed",
            "manifests": manifests,
            "data_hashes": input_hashes,
            "diagnostics": diagnostics,
            "collection_seconds": collection_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "output_hashes": {
                p.name: file_hash(p)
                for p in sorted(destination.iterdir())
                if p.name != "provenance.json"
            },
        },
    )
    if args.stage == "validation":
        selected, scores = choose_strength(
            read_csv(destination / "metrics.csv"), protocol["strengths"]
        )
        write_csv(args.output / "selection_scores.csv", scores)
        save_json(
            args.output / "selection_seal.json",
            {
                "smoke": args.smoke,
                "protocol_hash": config_hash(protocol),
                "selected": selected,
                "checkpoint_lock": before,
                "code_hashes": execution,
                "validation_data_hashes": input_hashes,
                "validation_output_hashes": tree_hashes(destination),
                "source_commit": meta["git_commit"],
            },
        )
        print(json.dumps(selected), flush=True)
    print(json.dumps(diagnostics), flush=True)


if __name__ == "__main__":
    main()
