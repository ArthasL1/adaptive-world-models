"""Seal validation decisions and evaluate paired native/projected Reacher dynamics."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from adaptive_world_models.adaptation import adapt
from adaptive_world_models.cli import provenance
from adaptive_world_models.data import file_hash
from adaptive_world_models.evaluation import support_batch
from adaptive_world_models.reacher_budget import load_tasks, summarize_arms
from adaptive_world_models.reacher_geometry import TRACE_METRICS, prediction_views, summarize
from adaptive_world_models.reacher_pilot import collect_tasks
from adaptive_world_models.reacher_revalidation import (
    audit_new_pairs,
    choose,
    grouped,
    read_gzip,
    tree_hashes,
    write_gzip,
)
from adaptive_world_models.reacher_structured import load_structured
from adaptive_world_models.replication import write_csv
from adaptive_world_models.revalidation import code_hashes, save_json
from adaptive_world_models.training import load_models, state_hash

ROOT = Path("outputs/reacher_structured_v1")
ARCHIVE = Path("results/reacher_structured_v1")
SEAL = ARCHIVE / "test_seal.json"


def seal_inputs(config):
    protocol = json.loads(Path("configs/reacher_budget.json").read_text())
    original = json.loads(
        Path("results/reacher_budget_v1/validation/selection_seal.json").read_text()
    )
    structured = json.loads((ARCHIVE / "validation/selection_seal.json").read_text())
    assert structured["code_hashes"] == code_hashes()
    for path, digest in structured["input_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    assert structured["checkpoint_hashes"] == tree_hashes(ROOT / "training")
    for path, digest in structured["archive_hashes"].items():
        assert file_hash(ARCHIVE / "validation" / path) == digest, path
    cells, _, _ = summarize_arms(read_gzip(ARCHIVE / "validation/metrics.csv.gz"))
    choices, _ = choose(cells, protocol)
    assert choices == structured["choices"]
    for seed in config["seeds"]:
        for method in ("maml", "pretrained"):
            old_state = torch.load(
                Path(f"outputs/reacher_budget_v1/training/seed_{seed}/{method}.pt"),
                weights_only=True,
            )["state_dict"]
            new_state = torch.load(
                ROOT / "training" / f"seed_{seed}/{method}.pt", weights_only=True
            )["state_dict"]
            for name in ("state_mean", "state_std", "delta_mean", "delta_std"):
                assert torch.equal(old_state[name], new_state[name]), (seed, method, name)
    # The old settings remain fixed for all three post-hoc views.
    selected = {"original": original["choices"]["updates1500"], "structured": choices}
    paths = [
        Path("configs/reacher_structure_test.json"),
        Path("scripts/evaluate_reacher_structure.py"),
        Path("scripts/specify_reacher_structure_test.py"),
        ARCHIVE / "validation/selection_seal.json",
        ARCHIVE / "validation/metrics.csv.gz",
    ]
    inputs = {**structured["input_hashes"], **{p.as_posix(): file_hash(p) for p in paths}}
    inputs.update(
        {(ROOT / "training" / p).as_posix(): h for p, h in structured["checkpoint_hashes"].items()}
    )
    return {
        "config": config,
        "selected": selected,
        "input_hashes": inputs,
        "code_hashes": code_hashes(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        "interpretation": "All choices and inputs locked before collecting or observing the fresh test.",
    }


def row_from_view(identity, values):
    return {
        **identity,
        "teacher_nmse": float(values["teacher"].mean()),
        "rollout_auc": float(values["nmse"].mean()),
        **{f"h{h}_nmse": float(values["nmse"][:, h - 1].mean()) for h in (1, 10, 50, 100)},
        **{f"episode_h100_{e}": float(values["nmse"][e, -1]) for e in range(8)},
        **{
            f"h100_{m}": float(values[m][:, -1].mean())
            for m in ("angle_mse", "velocity_nmse", "circle_defect")
        },
        "mean_circle_defect": float(values["circle_defect"].mean()),
        "projection_fallbacks": values["fallbacks"],
    }


def run(config, role):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    locked = json.loads(SEAL.read_text())
    assert locked["config"] == config and locked["code_hashes"] == code_hashes()
    for path, digest in locked["input_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    if role == "test":
        assert (
            subprocess.check_output(["git", "show", f"HEAD:{SEAL.as_posix()}"]) == SEAL.read_bytes()
        )
    output, archive = ROOT / f"{role}_diagnostics", ARCHIVE / f"{role}_diagnostics"
    output.mkdir(parents=True, exist_ok=False)
    archive.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + config["timeout_seconds"]
    if role == "validation":
        protocol = json.loads(Path("configs/reacher_budget.json").read_text())
        specs = protocol["validation_tasks"]
        datasets = [
            load_tasks(Path(f"data/reacher_revalidation_v1/validation/collection_{c}"))
            for c in range(3)
        ]
        data_root = Path("data/reacher_revalidation_v1/validation")
        support_seed = protocol["validation_support_seed"]
    else:
        specs = config["test_tasks"]
        audit_new_pairs(specs)
        data_root = Path("data/reacher_structured_v1/test")
        datasets = [
            collect_tasks(specs, config["data"], s, data_root / f"collection_{c}", deadline)[0]
            for c, s in enumerate(config["test_collection_seeds"])
        ]
        support_seed = config["test_support_seed"]
    for tasks in datasets:
        assert [t["id"] for t in tasks] == [t["id"] for t in specs]
    meta = provenance(config, {}, torch.device("cpu"))
    meta.update(
        scope=role,
        input_hashes=locked["input_hashes"],
        code_hashes=code_hashes(),
        data_hashes=tree_hashes(data_root),
        selection_seal_sha256=file_hash(SEAL),
        status="running",
    )
    save_json(archive / "provenance.json", meta)
    rows, supports = [], []
    old_config = json.loads(Path("configs/reacher_pilot.json").read_text())
    for seed in config["seeds"]:
        architectures = {
            "original": load_models(
                Path(f"outputs/reacher_budget_v1/training/seed_{seed}"),
                old_config,
                torch.device("cpu"),
            ),
            "structured": load_structured(ROOT / "training" / f"seed_{seed}"),
        }
        before = {
            f"{a}_{m}": state_hash(model.state_dict())
            for a, models in architectures.items()
            for m, model in models.items()
        }
        terms, predictions, ids = [], [], []
        for collection, tasks in enumerate(datasets):
            for index, task in enumerate(tasks):
                for budget in config["budgets"]:
                    sample_seed = support_seed + collection * 1000000 + index * 1000
                    batch = support_batch(task, 4, budget, sample_seed)
                    if budget == 100:
                        assert all(
                            torch.equal(x, y[:20])
                            for x, y in zip(
                                support_batch(task, 4, 20, sample_seed), batch, strict=True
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
                    for architecture, models in architectures.items():
                        for method in ("maml", "finetune"):
                            model = models["maml" if method == "maml" else "pretrained"]
                            selections = {
                                "frozen": {"learning_rate": 0.0, "steps": 0},
                                "selected": locked["selected"][architecture][f"{method}_k{budget}"],
                            }
                            if architecture == "structured":
                                selections["historical"] = locked["selected"]["original"][
                                    f"{method}_k{budget}"
                                ]
                            for adaptation, setting in selections.items():
                                if time.monotonic() > deadline:
                                    raise TimeoutError("Structured comparison deadline exceeded")
                                parameters = (
                                    OrderedDict(model.named_parameters())
                                    if not setting["steps"]
                                    else adapt(
                                        model, batch, setting["learning_rate"], setting["steps"]
                                    )
                                )
                                views = prediction_views(
                                    model, parameters, task["states"][4:], task["actions"][4:]
                                )
                                if architecture == "structured":
                                    views = {"angular_increment": views["raw"]}
                                for mode, values in views.items():
                                    identity = {
                                        "seed": seed,
                                        "collection": collection,
                                        "environment": task["id"],
                                        "group": specs[index]["group"],
                                        "budget": budget,
                                        "method": method,
                                        "adaptation": adaptation,
                                        "mode": mode,
                                    }
                                    rows.append(row_from_view(identity, values))
                                    terms.append(np.stack([values[m] for m in TRACE_METRICS], -1))
                                    predictions.append(values["states"])
                                    ids.append(identity)
            print(
                f"Completed {role} structure comparison seed={seed} collection={collection}",
                flush=True,
            )
        assert before == {
            f"{a}_{m}": state_hash(model.state_dict())
            for a, models in architectures.items()
            for m, model in models.items()
        }
        np.savez_compressed(
            output / f"seed_{seed}_traces.npz",
            terms=np.stack(terms),
            predictions=np.stack(predictions),
        )
        write_csv(output / f"seed_{seed}_trace_index.csv", ids)
    for items in grouped(supports, ("collection", "environment", "budget")).values():
        assert len({r["sha256"] for r in items}) == 1
    for items in grouped(
        [r for r in rows if r["adaptation"] == "frozen"],
        ("seed", "collection", "environment", "method", "mode"),
    ).values():
        assert len(items) == 2
        assert all(items[0][m] == items[1][m] for m in ("teacher_nmse", "h100_nmse"))
    cells, seeds, summary = summarize(rows)
    write_gzip(archive / "metrics.csv.gz", rows)
    for name, items in (
        ("support_samples", supports),
        ("seed_collection_summary", cells),
        ("seed_summary", seeds),
        ("summary", summary),
    ):
        write_csv(archive / f"{name}.csv", items)
    for path, digest in locked["input_hashes"].items():
        assert file_hash(Path(path)) == digest, path
    assert code_hashes() == locked["code_hashes"]
    assert tree_hashes(data_root) == meta["data_hashes"]
    meta.update(
        status="completed",
        records=len(rows),
        elapsed_seconds=time.monotonic() - started,
        output_hashes=tree_hashes(output),
        report_and_slides_unchanged=True,
        interpretation=f"Completed paired {role} comparison; descriptive three-seed results, no report changes.",
    )
    save_json(archive / "provenance.json", meta)
    save_json(archive / "archive_hashes.json", tree_hashes(archive))
    print(
        json.dumps(
            {
                "status": "completed",
                "role": role,
                "records": len(rows),
                "seconds": meta["elapsed_seconds"],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--role", choices=("validation", "test"))
    args = parser.parse_args()
    config = json.loads(Path("configs/reacher_structure_test.json").read_text())
    if args.seal:
        if SEAL.exists():
            raise FileExistsError(SEAL)
        save_json(SEAL, seal_inputs(config))
        print(f"Sealed decisions at {SEAL}")
    elif args.role:
        run(config, args.role)
    else:
        parser.error("Choose --seal or --role")


if __name__ == "__main__":
    main()
