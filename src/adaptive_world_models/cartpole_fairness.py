"""Match pooled source draws, seal validation choices, and test fresh Cartpole tasks."""

import argparse
import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .adaptation import prediction_loss
from .boundary import verify_historical
from .cli import provenance
from .config import load_config
from .conservative import collection_config as conservative_config
from .context_run import target_config, validation_cases
from .data import collect, file_hash, load_dataset
from .diversity import (
    historical_audit,
    load_sources,
    sample_source,
    selection_score,
    task_schedule,
)
from .evaluation import support_batch
from .models import DynamicsModel
from .reacher_pilot import prediction_errors
from .reacher_revalidation import (
    candidates,
    choose,
    parameter_path,
    summarize,
    tree_hashes,
    write_gzip,
)
from .replication import pinned_json, streams, verify_dataset_identity, write_csv
from .revalidation import code_hashes, save_json
from .training import state_hash

PROTOCOL = Path("configs/cartpole_fairness.json")
ROOT = Path("outputs/cartpole_fairness_v1")
ARCHIVE = Path("results/cartpole_fairness_v1")
DATA = Path("data/cartpole_fairness_v1")
METHODS = ("maml", "pooled96", "pooled164")


def inputs(protocol):
    """Bind historical source/checkpoint inputs to their published seals."""
    seal = pinned_json(
        protocol["reference_commit"], "results/cartpole_diversity_selection_v1/selection_seal.json"
    )
    base = Path("outputs/cartpole_diversity_v1")
    for name, digest in seal["checkpoint_hashes"].items():
        assert file_hash(base / name) == digest
    data = Path("data/cartpole_diversity_v1")
    for name, digest in seal["input_hashes"].items():
        assert file_hash(data / name) == digest
    # The boundary study already pinned and audited the sole child-lookup refactor.
    # Keep its exact historical check instead of accepting arbitrary source changes.
    historical = verify_historical(json.loads(Path("configs/cartpole_boundary.json").read_text()))
    conservative = pinned_json(
        protocol["reference_commit"],
        "results/cartpole_conservative_selection_v1/selection_seal.json",
    )
    val = Path("data/cartpole_conservative_v1/validation")
    assert tree_hashes(val) == conservative["validation_data_hashes"]
    paths = [Path("configs/cartpole_diversity.json"), Path("configs/cartpole_conservative.json")]
    return {
        "historical_audit": historical,
        "historical_checkpoints": seal["checkpoint_hashes"],
        "source_and_checkpoint_validation": seal["input_hashes"],
        "adaptation_validation": tree_hashes(val),
        "configs": {p.as_posix(): file_hash(p) for p in paths},
    }


def make_model(state):
    normalization = {n: state[n] for n in ("state_mean", "state_std", "delta_mean", "delta_std")}
    model = DynamicsModel(5, 1, 64, normalization)
    model.load_state_dict(state)
    return model


def train_pooled(tasks, cases, historical, seed, count, output, deadline, iterations=1500):
    """Replay the original loop exactly, changing only pooled batch size for 164."""
    original = Path("outputs/cartpole_diversity_v1/tasks9") / f"seed_{seed}"
    initial = torch.load(original / "random_init.pt", weights_only=True)["state_dict"]
    model = make_model(initial)
    settings = {**historical["training"], "pooled_batch_size": count}
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
    best, best_state, best_iteration = float("inf"), None, None
    schedule_digest, data_digest = hashlib.sha256(), hashlib.sha256()
    lookup = {(t["parent"], t["child"]): t for t in tasks}
    output.mkdir(parents=True, exist_ok=False)
    records = []
    started = time.monotonic()
    with (output / "training.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        for iteration in range(1, iterations + 1):
            if time.monotonic() > deadline:
                raise TimeoutError("Source exposure stage deadline exceeded")
            optimizer.zero_grad()
            schedule = task_schedule(seed, iteration, settings["meta_batch_size"])
            losses = []
            for parent, child in schedule:
                schedule_digest.update(bytes((parent, child)))
                task = lookup.get((parent, child), lookup[parent, 0])
                _, batch = sample_source(task, "pretrained", settings, seed, iteration)
                for tensor in batch:
                    data_digest.update(tensor.numpy().tobytes())
                loss = prediction_loss(model, OrderedDict(model.named_parameters()), batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite source loss; preserve run")
                (loss / len(schedule)).backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            if iteration % settings["validate_every"] == 0 or iteration == iterations:
                score, _ = selection_score(model, cases, historical["adaptation"])
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite checkpoint score; preserve run")
                record = {
                    "iteration": iteration,
                    "loss": float(np.mean(losses)),
                    "validation_h10_nmse": score,
                    "elapsed_seconds": time.monotonic() - started,
                }
                records.append(record)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if score < best:
                    best, best_state, best_iteration = (
                        score,
                        copy.deepcopy(model.state_dict()),
                        iteration,
                    )
                if iteration % 500 == 0 or iteration == iterations:
                    print(
                        f"pooled{count} seed={seed} step={iteration} best={best_iteration}",
                        flush=True,
                    )
    result = {
        "seed": seed,
        "method": f"pooled{count}",
        "best_iteration": best_iteration,
        "validation_score": best,
        "elapsed_seconds": time.monotonic() - started,
        "initial_state_sha256": state_hash(initial),
        "final_state_sha256": state_hash(model.state_dict()),
        "selected_state_sha256": state_hash(best_state),
        "task_schedule_sha256": schedule_digest.hexdigest(),
        "sample_stream_sha256": data_digest.hexdigest(),
        "source_transition_draws": iterations * 4 * count,
        "outer_target_terms": iterations * 4 * count,
        "unique_source_transitions": 10800,
        "optimizer_updates": iterations,
        "pooled_batch_size": count,
    }
    if count == 96 and iterations == 1500:
        reference = torch.load(original / "pretrained.pt", weights_only=True)
        for name in (
            "best_iteration",
            "validation_score",
            "initial_state_sha256",
            "final_state_sha256",
            "selected_state_sha256",
            "task_schedule_sha256",
            "sample_stream_sha256",
            "source_transition_draws",
            "outer_target_terms",
            "unique_source_transitions",
        ):
            assert result[name] == reference[name], name
        old_records = [
            json.loads(s) for s in (original / "pretrained_training.jsonl").read_text().splitlines()
        ]
        assert len(old_records) == len(records)
        for old, new in zip(old_records, records, strict=True):
            for name in ("iteration", "loss", "validation_h10_nmse"):
                assert old[name] == new[name], (seed, name)
        result["exact_historical_replay"] = True
    torch.save({"state_dict": best_state, **result}, output / "model.pt")
    torch.save(
        {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict()},
        output / "terminal.pt",
    )
    save_json(output / "audit.json", result)
    return result


def load_validation():
    protocol = json.loads(Path("configs/cartpole_conservative.json").read_text())
    result = []
    for collection in range(3):
        config = conservative_config(protocol, "validation", collection)
        dataset, _ = verify_dataset_identity(
            Path("data/cartpole_conservative_v1/validation") / f"collection_{collection}", config
        )
        result.append(dataset)
    return result


def test_config(protocol, collection):
    source = load_config("configs/cartpole_multistep_single.json")
    return {
        "domain": "cartpole",
        "task": "swingup",
        "data": {
            **source["data"],
            "seed": protocol["test_collection_seeds"][collection],
            "episodes_per_environment": 12,
            "support_episodes": 4,
        },
        "environments": protocol["test_environments"],
    }


def audit_targets(protocol):
    tasks = [t for ts in protocol["test_environments"].values() for t in ts]
    pairs = {(t["actuator_scale"], t["damping_addition"]) for t in tasks}
    assert len(pairs) == len(tasks) == 28
    all_streams = set()
    for collection in range(3):
        new = streams(test_config(protocol, collection))
        assert not all_streams & new
        all_streams |= new
    return historical_audit(all_streams, pairs)


def models(seed, trained):
    old = Path("outputs/cartpole_diversity_v1/tasks9") / f"seed_{seed}"
    paths = {
        "maml": old / "maml.pt",
        "pooled96": old / "pretrained.pt",
        "pooled164": trained / f"seed_{seed}/pooled164/model.pt",
    }
    return {
        name: make_model(torch.load(p, weights_only=True)["state_dict"])
        for name, p in paths.items()
    }


def select(rows, protocol):
    if not rows or any(r["role"] != "validation" for r in rows):
        raise ValueError("Selection requires validation records")
    identities = {}
    for row in rows:
        key = (row["method"], int(row["budget"]), row["candidate"])
        value = tuple(str(row[k]) for k in ("seed", "collection", "environment", "group"))
        group = identities.setdefault(key, set())
        if value in group:
            raise ValueError("Duplicate validation record")
        group.add(value)
    reference = next(iter(identities.values()))
    expected = {
        (m, k, c["candidate"])
        for m in METHODS
        for k in protocol["budgets"]
        for c in candidates(protocol)
    }
    if set(identities) != expected or any(v != reference for v in identities.values()):
        raise ValueError("Missing or unpaired validation outcomes")
    if {r["group"] for r in rows} != {"single", "composition", "ood"}:
        raise ValueError("Missing validation group")
    cells, _, _ = summarize(rows)
    return choose(cells, protocol)


def evaluate(
    datasets, protocol, role, destination, archive, trained, deadline, choices=None, smoke=False
):
    all_rows, all_supports = [], []
    for seed in [0] if smoke else protocol["seeds"]:
        model_set = models(seed, trained)
        before = {m: state_hash(x.state_dict()) for m, x in model_set.items()}
        rows, traces = [], []
        for collection, dataset in enumerate(datasets):
            for index, (split, task) in enumerate((s, t) for s, ts in dataset.items() for t in ts):
                for budget in protocol["budgets"]:
                    sample_seed = (
                        protocol[f"{role}_support_seed"] + collection * 1000000 + index * 1000
                    )
                    batch = support_batch(task, 4, budget, sample_seed)
                    if budget == 100:
                        small = support_batch(task, 4, 20, sample_seed)
                        assert all(
                            torch.equal(a, b[:20]) for a, b in zip(small, batch, strict=True)
                        )
                    all_supports.append(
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
                    for method, model in model_set.items():
                        settings = candidates(protocol)
                        if role == "test":
                            selected = choices[f"{method}_k{budget}"]
                            fixed = (
                                choices[f"pooled96_k{budget}"]
                                if method.startswith("pooled")
                                else selected
                            )
                            settings = list(
                                {
                                    c["candidate"]: c
                                    for c in (settings[0], settings[-1], selected, fixed)
                                }.values()
                            )
                            reported = [
                                ("frozen", "zero"),
                                ("legacy", "lr0.1_s20"),
                                ("selected", selected["candidate"]),
                                ("fixed96", fixed["candidate"]),
                            ]
                        else:
                            reported = [(s["candidate"], s["candidate"]) for s in settings]
                        parameters = parameter_path(model, batch, settings)
                        outcomes = {}
                        for s in settings:
                            if time.monotonic() > deadline:
                                raise TimeoutError(
                                    "Evaluation deadline exceeded; retain partial outputs"
                                )
                            values = prediction_errors(
                                model,
                                parameters[s["candidate"]],
                                task["states"][4:],
                                task["actions"][4:],
                            )
                            if not np.isfinite(values).all():
                                raise FloatingPointError(
                                    f"Nonfinite {role} {seed} {task['id']} {method} {s}"
                                )
                            outcomes[s["candidate"]] = values
                        for label, candidate in reported:
                            values = outcomes[candidate]
                            rows.append(
                                {
                                    "role": role,
                                    "seed": seed,
                                    "collection": collection,
                                    "environment": task["id"],
                                    "group": split.split("_", 1)[1],
                                    "budget": budget,
                                    "method": method,
                                    "candidate": label,
                                    "teacher_nmse": float(values[..., 1].mean()),
                                    "rollout_auc": float(values[..., 0].mean()),
                                    **{
                                        f"h{h}_nmse": float(values[:, h - 1, 0].mean())
                                        for h in (1, 10, 50, 100)
                                    },
                                    **{
                                        f"episode_h100_{e}": float(values[e, -1, 0])
                                        for e in range(8)
                                    },
                                }
                            )
                            traces.append(values)
            print(f"Evaluated {role} seed={seed} collection={collection}", flush=True)
        assert before == {m: state_hash(x.state_dict()) for m, x in model_set.items()}
        write_csv(destination / f"seed_{seed}_records.csv", rows)
        np.savez_compressed(destination / f"seed_{seed}_traces.npz", values=np.stack(traces))
        all_rows.extend(rows)
    cells, seeds, summary = summarize(all_rows)
    write_gzip(archive / "records.csv.gz", all_rows)
    for name, values in (
        ("cells", cells),
        ("seeds", seeds),
        ("summary", summary),
        ("supports", all_supports),
    ):
        write_csv(archive / f"{name}.csv", values)
    return all_rows


def verify_seal(protocol):
    seal = json.loads((ARCHIVE / "validation/selection_seal.json").read_text())
    assert not seal["smoke"]
    assert seal == pinned_json("HEAD", (ARCHIVE / "validation/selection_seal.json").as_posix())
    assert seal["protocol"] == protocol and seal["code_hashes"] == code_hashes()
    assert seal["inputs"] == inputs(protocol)
    assert seal["training_hashes"] == tree_hashes(ROOT / "training")
    assert seal["validation_hashes"] == tree_hashes(ROOT / "validation")
    from .reacher_revalidation import read_gzip

    choices, _ = select(read_gzip(ARCHIVE / "validation/records.csv.gz"), protocol)
    assert choices == seal["choices"]
    for name, digest in seal["archive_hashes"].items():
        assert file_hash(ARCHIVE / "validation" / name) == digest
    return seal


def run(stage):
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol["seeds"] == [0, 1, 2] and protocol["budgets"] == [20, 100]
    assert protocol["source_updates"] == 1500 and protocol["pooled_batch_sizes"] == [96, 164]
    assert protocol["learning_rates"] == [0.001, 0.01, 0.05, 0.1]
    assert protocol["update_steps"] == [1, 5, 10, 20] and protocol["group_harm_guard"] == 1.1
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = provenance(protocol, {}, torch.device("cpu"))
    smoke = stage == "smoke"
    if meta["git_dirty"] and not smoke:
        raise ValueError("Full stages require clean committed source")
    locked, execution = inputs(protocol), code_hashes()
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    root, archive = (
        (
            Path("outputs/cartpole_fairness_smoke_v2"),
            Path("outputs/cartpole_fairness_smoke_v2/archive"),
        )
        if smoke
        else (ROOT, ARCHIVE)
    )
    if stage in ("train-validate", "smoke"):
        if root.exists() or archive.exists():
            raise FileExistsError(root)
        audit_targets(protocol)
        root.mkdir(parents=True)
        (archive / "validation").mkdir(parents=True)
        save_json(root / "running.json", {**meta, "status": "running"})
        history = json.loads(Path("configs/cartpole_diversity.json").read_text())
        tasks = load_sources(Path("data/cartpole_diversity_v1/source"), history)["tasks9"]
        source = load_config(history["reference_config"])
        config = target_config(history, source, "validation")
        validation, _ = load_dataset(
            Path("data/cartpole_diversity_v1/validation"), config, torch.device("cpu")
        )
        cases = validation_cases(validation, history)
        if smoke:
            cases = [next(c for c in cases if c[0] == split) for split in validation]
        training = []
        for seed in [0] if smoke else protocol["seeds"]:
            for count in (96, 164):
                result = train_pooled(
                    tasks,
                    cases,
                    history,
                    seed,
                    count,
                    root / f"training/seed_{seed}/pooled{count}",
                    deadline,
                    iterations=2 if smoke else 1500,
                )
                training.append(result)
            assert training[-1]["task_schedule_sha256"] == training[-2]["task_schedule_sha256"]
        (root / "validation").mkdir()
        datasets = load_validation()
        if smoke:
            datasets = [{s: ts[:1] for s, ts in datasets[0].items()}]
        rows = evaluate(
            datasets,
            protocol,
            "validation",
            root / "validation",
            archive / "validation",
            root / "training",
            deadline,
            smoke=smoke,
        )
        choices, scores = select(rows, protocol)
        write_csv(archive / "validation/candidate_scores.csv", scores)
        save_json(archive / "validation/training_audit.json", training)
        for seed in [0] if smoke else protocol["seeds"]:
            for count in (96, 164):
                path = root / f"training/seed_{seed}/pooled{count}/training.jsonl"
                (archive / f"validation/seed_{seed}_pooled{count}_training.jsonl").write_bytes(
                    path.read_bytes()
                )
        role, manifest = "validation", None
    else:
        seal = verify_seal(protocol)
        audit_targets(protocol)
        for p in (root / "test", archive / "test", DATA):
            p.mkdir(parents=True, exist_ok=False)
        datasets, manifest = [], []
        for collection in range(3):
            config = test_config(protocol, collection)
            path = DATA / f"collection_{collection}"
            manifest.append(collect(config, path))
            dataset, _ = verify_dataset_identity(path, config)
            datasets.append(dataset)
        rows = evaluate(
            datasets,
            protocol,
            "test",
            root / "test",
            archive / "test",
            root / "training",
            deadline,
            choices=seal["choices"],
        )
        verify_seal(protocol)
        role = "test"
    assert execution == code_hashes() and locked == inputs(protocol)
    completed = {
        **meta,
        "status": "completed",
        "smoke": smoke,
        "role": role,
        "interpretation": "Source-exposure control; descriptive three-seed comparison",
        "inputs": locked,
        "code_hashes": execution,
        "records": len(rows),
        "elapsed_seconds": time.monotonic() - started,
        "manifests": manifest,
        "raw_hashes": tree_hashes(root / role),
    }
    if role == "test":
        completed["data_hashes"] = tree_hashes(DATA)
    save_json(archive / role / "provenance.json", completed)
    if role == "validation":
        save_json(
            archive / "validation/selection_seal.json",
            {
                "protocol": protocol,
                "smoke": smoke,
                "training_commit": meta["git_commit"],
                "inputs": locked,
                "code_hashes": execution,
                "training_hashes": tree_hashes(root / "training"),
                "validation_hashes": tree_hashes(root / "validation"),
                "choices": choices,
                "archive_hashes": tree_hashes(archive / "validation"),
            },
        )
    print(
        f"Completed {stage}: {len(rows)} records in {time.monotonic() - started:.2f}s", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train-validate", "test"))
    run(parser.parse_args().stage)
