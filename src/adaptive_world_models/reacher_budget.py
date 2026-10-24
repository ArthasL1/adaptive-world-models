"""Paired Reacher training-budget contrast with exact historical prefix verification."""

import argparse
import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .data import file_hash, fit_normalization, sample_batch, transitions
from .evaluation import checkpoint_score, support_batch
from .models import DynamicsModel
from .reacher_pilot import collect_tasks, prediction_errors
from .reacher_revalidation import (
    METRICS,
    audit_new_pairs,
    candidates,
    checkpoint_lock,
    choose,
    grouped,
    parameter_path,
    read_gzip,
    summarize,
    tree_hashes,
    write_gzip,
)
from .replication import pinned_json, write_csv
from .revalidation import code_hashes, save_json
from .training import load_models, state_hash

ROOT = Path("outputs/reacher_budget_v1")
ARCHIVE = Path("results/reacher_budget_v1")


def load_tasks(directory):
    manifest = json.loads((directory / "manifest_reacher.json").read_text())
    tasks = []
    for item in manifest["files"]:
        path = directory / item["path"]
        assert file_hash(path) == item["sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            tasks.append(
                {
                    "id": item["id"],
                    **{k: torch.from_numpy(arrays[k]) for k in ("states", "actions")},
                }
            )
    return tasks


def historical_lock(protocol):
    old = pinned_json(protocol["reference_commit"], "configs/reacher_revalidation.json")
    assert old == json.loads(Path("configs/reacher_revalidation.json").read_text())
    lock = checkpoint_lock(old)
    hashes = pinned_json(
        protocol["reference_commit"], "results/reacher_revalidation_v1/archive_hashes.json"
    )
    for name, digest in hashes.items():
        assert file_hash(Path("results/reacher_revalidation_v1") / name) == digest
    meta = pinned_json(
        protocol["reference_commit"], "results/reacher_revalidation_v1/validation/provenance.json"
    )
    current = code_hashes()
    assert all(current[k] == v for k, v in meta["code_hashes"].items())
    for path, digest in meta["data_hashes"].items():
        assert file_hash(Path(path)) == digest
    for path, digest in meta["output_hashes"].items():
        assert file_hash(Path("outputs/reacher_revalidation_v1/validation") / path) == digest
    return {"pilot": lock, "prior_archive": hashes, "validation_data": meta["data_hashes"]}


def training_config(protocol):
    config = pinned_json(protocol["reference_commit"], "configs/reacher_pilot.json")
    config["training"]["iterations"] = 1500
    config["training"]["timeout_seconds"] = 900
    return config


def validate_protocol(protocol):
    previous = pinned_json(protocol["reference_commit"], "configs/reacher_revalidation.json")
    for field in (
        "seeds",
        "budgets",
        "learning_rates",
        "update_steps",
        "group_harm_guard",
        "data",
        "validation_tasks",
        "validation_collection_seeds",
        "validation_support_seed",
    ):
        assert protocol[field] == previous[field], field
    assert protocol["training_budgets"] == [300, 1500]
    assert len(protocol["test_tasks"]) == 24
    pairs = {(t["shoulder_scale"], t["wrist_scale"]) for t in protocol["test_tasks"]}
    assert len(pairs) == 24 and len({t["id"] for t in protocol["test_tasks"]}) == 24
    assert {g: len(v) for (g,), v in grouped(protocol["test_tasks"], ("group",)).items()} == {
        "single": 8,
        "composition": 8,
        "ood": 8,
    }
    for t in protocol["test_tasks"]:
        a, b = t["shoulder_scale"], t["wrist_scale"]
        assert min(a, b) > 0 and np.isfinite([a, b]).all()
        if t["group"] == "single":
            assert (a == 1) != (b == 1) and 0.6 <= min(a, b) <= max(a, b) <= 1.4
        elif t["group"] == "composition":
            assert a != 1 and b != 1 and 0.6 <= min(a, b) <= max(a, b) <= 1.4
        else:
            assert min(a, b) < 0.6 or max(a, b) > 1.4


def prefix_audit(reference, model, best_state, best_iteration, best_score, digest, terms, records):
    old = torch.load(reference, weights_only=True)
    assert state_hash(model.state_dict()) == old["final_state_sha256"]
    assert state_hash(best_state) == old["selected_state_sha256"]
    assert best_iteration == old["best_iteration"] and best_score == old["validation_score"]
    assert digest.hexdigest() == old["sample_stream_sha256"]
    assert terms == old["outer_target_terms"]
    logs = [
        json.loads(line)
        for line in reference.with_name(reference.stem + "_training.jsonl").read_text().splitlines()
    ]
    assert len(logs) == len(records)
    for new, previous in zip(records, logs, strict=True):
        assert all(
            new[k] == previous[k] for k in ("iteration", "loss", "validation_post_adaptation_nmse")
        )
    return {
        "selected_state_sha256": state_hash(best_state),
        "final_state_sha256": state_hash(model.state_dict()),
        "sample_stream_sha256": digest.hexdigest(),
        "best_iteration": best_iteration,
        "source_transition_draws": 300 * 4 * 164,
        "exact_prefix_verified": True,
    }


def train_budget(dataset, config, seed, output, reference=None):
    """Preserve original train() numerics; add snapshots and a strict 300-step audit."""
    torch.manual_seed(seed)
    normalization = fit_normalization(dataset["train"])
    example = dataset["train"][0]
    initial = DynamicsModel(
        example["states"].shape[-1],
        example["actions"].shape[-1],
        config["model"]["width"],
        normalization,
    )
    models = {m: copy.deepcopy(initial) for m in ("pretrained", "maml", "random_init")}
    settings = config["training"]
    assert settings["outer_objective"] == {"mode": "single_step", "horizon": 1}
    tasks = dataset["train"]
    n = config["data"]["support_episodes"]
    support = [transitions(t, 0, n) for t in tasks]
    query = [transitions(t, n, len(t["states"])) for t in tasks]
    pooled = [transitions(t, 0, len(t["states"])) for t in tasks]
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "snapshots"
    snapshots.mkdir()
    if reference:
        old_initial = torch.load(reference / "random_init.pt", weights_only=True)["state_dict"]
        assert state_hash(initial.state_dict()) == state_hash(old_initial)
    audits, metadata = {}, {}
    for method in ("pretrained", "maml"):
        model = models[method]
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
        best_score, best_state, best_iteration = float("inf"), None, None
        digest, terms, records = hashlib.sha256(), 0, []
        started = time.monotonic()
        with (output / f"{method}_training.jsonl").open("w", encoding="utf-8", newline="\n") as log:
            for iteration in range(1, settings["iterations"] + 1):
                if time.monotonic() - started > settings["timeout_seconds"]:
                    raise TimeoutError("Training budget stage exceeded its fixed deadline")
                optimizer.zero_grad()
                indices = rng.choice(len(tasks), settings["meta_batch_size"], replace=False)
                losses = []
                for index in indices:
                    digest.update(int(index).to_bytes(4, "little"))
                    if method == "maml":
                        batch_support = sample_batch(
                            support[index],
                            settings["support_size"],
                            rng,
                            nested=settings.get("nested_support", False),
                        )
                        batch = sample_batch(query[index], settings["query_size"], rng)
                        for tensor in batch_support:
                            digest.update(tensor.detach().cpu().numpy().tobytes())
                        parameters = adapt(
                            model,
                            batch_support,
                            settings["inner_lr"],
                            settings["inner_steps"],
                            create_graph=True,
                        )
                    else:
                        batch = sample_batch(pooled[index], settings["pooled_batch_size"], rng)
                        parameters = OrderedDict(model.named_parameters())
                    terms += len(batch[0])
                    loss = prediction_loss(model, parameters, batch)
                    for tensor in batch[:2]:
                        digest.update(tensor.detach().cpu().numpy().tobytes())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Nonfinite training loss: {method}, {seed}, {iteration}"
                        )
                    (loss / len(indices)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if (
                    iteration % settings["validate_every"] == 0
                    or iteration == settings["iterations"]
                ):
                    score = checkpoint_score(model, dataset["validation"], config)
                    if not np.isfinite(score):
                        raise FloatingPointError(
                            "Nonfinite validation checkpoint; preserve the run"
                        )
                    record = {
                        "iteration": iteration,
                        "loss": float(np.mean(losses)),
                        "validation_post_adaptation_nmse": score,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    records.append(record)
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "iteration": iteration,
                            "sample_stream_sha256": digest.hexdigest(),
                        },
                        snapshots / f"{method}_{iteration}.pt",
                    )
                    if score < best_score:
                        best_score, best_state, best_iteration = (
                            score,
                            copy.deepcopy(model.state_dict()),
                            iteration,
                        )
                    if iteration % 300 == 0 or iteration == settings["iterations"]:
                        print(
                            f"{method} seed={seed} updates={iteration} score={score:.6f} best={best_iteration}",
                            flush=True,
                        )
                if iteration == 300 and reference:
                    audits[method] = prefix_audit(
                        reference / f"{method}.pt",
                        model,
                        best_state,
                        best_iteration,
                        best_score,
                        digest,
                        terms,
                        records,
                    )
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "rng_state": rng.bit_generator.state,
                            "iteration": 300,
                        },
                        output / f"{method}_resume_300.pt",
                    )
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng_state": rng.bit_generator.state,
                    "iteration": settings["iterations"],
                },
                output / f"{method}_resume_final.pt",
            )
        result = {
            "seed": seed,
            "method": method,
            "best_iteration": best_iteration,
            "validation_score": best_score,
            "elapsed_seconds": time.monotonic() - started,
            "final_state_sha256": state_hash(model.state_dict()),
            "selected_state_sha256": state_hash(best_state),
            "sample_stream_sha256": digest.hexdigest(),
            "outer_target_terms": terms,
            "source_transition_draws": settings["iterations"]
            * settings["meta_batch_size"]
            * (
                settings["support_size"] + settings["query_size"]
                if method == "maml"
                else settings["pooled_batch_size"]
            ),
            "checkpoint_selection": config["checkpoint_selection"],
            "outer_objective": settings["outer_objective"],
        }
        torch.save({**result, "state_dict": best_state}, output / f"{method}.pt")
        model.load_state_dict(best_state)
        metadata[method] = result
    torch.save({"state_dict": initial.state_dict(), "seed": seed}, output / "random_init.pt")
    save_json(output / "prefix_audit.json", audits)
    save_json(output / "metadata.json", metadata)
    return models, audits, metadata


def summarize_arms(rows):
    result = [[], [], []]
    for (arm,), items in grouped(rows, ("arm",)).items():
        for destination, values in zip(result, summarize(items), strict=True):
            destination.extend({"arm": arm, **r} for r in values)
    return result


def numeric_records(rows):
    """Keep reused and freshly computed identity fields in the same grouping domain."""
    return [
        {
            k: int(v) if k in ("seed", "collection", "budget", "sample_seed") else v
            for k, v in row.items()
        }
        for row in rows
    ]


def select_arms(cells, protocol):
    choices, scores = {}, []
    for (arm,), rows in grouped(cells, ("arm",)).items():
        selected, ranked = choose(rows, protocol)
        choices[arm] = selected
        scores.extend({"arm": arm, **r} for r in ranked)
    return choices, scores


def evaluate(
    models,
    datasets,
    tasks,
    protocol,
    seed,
    arm,
    role,
    output,
    deadline,
    selection=None,
    smoke=False,
):
    rows, traces, supports = [], [], []
    before = {k: state_hash(v.state_dict()) for k, v in models.items()}
    for collection, dataset in enumerate(datasets):
        for index, task in enumerate(dataset):
            for budget in protocol["budgets"]:
                sample_seed = protocol[f"{role}_support_seed"] + collection * 1000000 + index * 1000
                batch = support_batch(task, 4, budget, sample_seed)
                if budget == 100:
                    assert all(
                        torch.equal(x, y[:20])
                        for x, y in zip(support_batch(task, 4, 20, sample_seed), batch, strict=True)
                    )
                supports.append(
                    {
                        "arm": arm,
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
                    settings = candidates(protocol)
                    if role == "test":
                        chosen = selection[arm][f"{method}_k{budget}"]
                        fixed = selection["updates300"][f"{method}_k{budget}"]
                        settings = list(
                            {
                                r["candidate"]: r
                                for r in (settings[0], settings[-1], chosen, fixed)
                            }.values()
                        )
                    paths = parameter_path(model, batch, settings)
                    outcomes = {}
                    for setting in settings:
                        if time.monotonic() > deadline:
                            raise TimeoutError("Reacher budget evaluation deadline exceeded")
                        values = prediction_errors(
                            model,
                            paths[setting["candidate"]],
                            task["states"][4:],
                            task["actions"][4:],
                        )
                        if not np.isfinite(values).all():
                            save_json(
                                output / f"failure_{arm}_{seed}.json",
                                {
                                    "collection": collection,
                                    "task": task["id"],
                                    "budget": budget,
                                    "method": method,
                                    "setting": setting,
                                },
                            )
                            raise FloatingPointError(
                                "Nonfinite evaluation; preserve all failed outcomes"
                            )
                        outcomes[setting["candidate"]] = values
                    reported = (
                        [(s["candidate"], s["candidate"]) for s in settings]
                        if role == "validation"
                        else [
                            ("frozen", "zero"),
                            ("legacy", "lr0.1_s20"),
                            ("selected", chosen["candidate"]),
                            ("fixed300", fixed["candidate"]),
                        ]
                    )
                    for label, candidate in reported:
                        values = outcomes[candidate]
                        rows.append(
                            {
                                "arm": arm,
                                "seed": seed,
                                "collection": collection,
                                "environment": task["id"],
                                "group": tasks[index]["group"],
                                "budget": budget,
                                "method": method,
                                "candidate": label,
                                "teacher_nmse": float(values[..., 1].mean()),
                                "rollout_auc": float(values[..., 0].mean()),
                                **{
                                    f"h{h}_nmse": float(values[:, h - 1, 0].mean())
                                    for h in (1, 10, 50, 100)
                                },
                                **{f"episode_h100_{e}": float(values[e, -1, 0]) for e in range(8)},
                            }
                        )
                        traces.append(values)
        print(f"Evaluated {role} {arm} seed={seed} collection={collection}", flush=True)
    assert before == {k: state_hash(v.state_dict()) for k, v in models.items()}
    terms = np.stack(traces)
    assert np.array_equal(terms[:, :, 0, 0], terms[:, :, 0, 1])
    np.savez_compressed(output / f"{arm}_seed_{seed}_traces.npz", terms=terms)
    write_gzip(output / f"{arm}_seed_{seed}_metrics.csv.gz", rows)
    return rows, supports


def verify_selection(protocol):
    root = ARCHIVE / "validation"
    seal = json.loads((root / "selection_seal.json").read_text())
    assert seal == pinned_json("HEAD", (root / "selection_seal.json").as_posix())
    assert seal["protocol"] == protocol and seal["code_hashes"] == code_hashes()
    assert seal["historical_lock"] == historical_lock(protocol)
    for path, digest in seal["training_hashes"].items():
        assert file_hash(ROOT / "training" / path) == digest
    for path, digest in seal["archive_hashes"].items():
        assert file_hash(root / path) == digest
    choices, _ = select_arms(summarize_arms(read_gzip(root / "metrics.csv.gz"))[0], protocol)
    assert choices == seal["choices"]
    return seal


def archive_evaluation(rows, supports, output, archive, meta):
    cells, seeds, summary = summarize_arms(rows)
    write_gzip(archive / "metrics.csv.gz", rows)
    for name, items in (
        ("support_samples", supports),
        ("seed_collection_summary", cells),
        ("seed_summary", seeds),
        ("summary", summary),
    ):
        write_csv(archive / f"{name}.csv", items)
    for items in grouped(supports, ("collection", "environment", "budget")).values():
        assert len({r["sha256"] for r in items}) == 1
    for items in grouped(
        [r for r in rows if r["candidate"] in ("zero", "frozen")],
        ("arm", "seed", "collection", "environment", "method"),
    ).values():
        assert len(items) == 2 and all(
            float(items[0][m]) == float(items[1][m]) for m in METRICS[:6]
        )
    meta.update(records=len(rows), status="completed", output_hashes=tree_hashes(output))
    meta["output_hashes"].pop("provenance.json", None)
    save_json(output / "provenance.json", meta)
    save_json(archive / "provenance.json", meta)
    return cells


def run_training(protocol, smoke=False):
    meta = provenance(protocol, {}, torch.device("cpu"))
    if not smoke and meta["git_dirty"]:
        raise ValueError("Training requires clean committed source")
    lock, code = historical_lock(protocol), code_hashes()
    audit_new_pairs(protocol["test_tasks"])
    base = ROOT / "smoke" if smoke else ROOT
    output, archive = base / "validation", base / "archive" if smoke else ARCHIVE / "validation"
    for path in (output, archive, base / "training"):
        path.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    config = training_config(protocol)
    dataset = {
        "train": load_tasks(Path("data/reacher_pilot_v1/source")),
        "validation": load_tasks(Path("data/reacher_pilot_v1/validation_0")),
    }
    datasets = [
        load_tasks(Path(f"data/reacher_revalidation_v1/validation/collection_{c}"))
        for c in range(3)
    ]
    tasks = protocol["validation_tasks"]
    if smoke:
        config["training"].update(iterations=2, validate_every=2)
        dataset = {k: v[:3] for k, v in dataset.items()}
        config["training"]["meta_batch_size"] = 3
        datasets, tasks = [datasets[0][:3]], tasks[:3]
    meta.update(
        smoke=smoke,
        code_hashes=code,
        historical_lock=lock,
        training_config=config,
        interpretation="Validation-only training-budget comparison; no new test observations",
    )
    save_json(output / "provenance.json", {**meta, "status": "running"})
    rows, supports, training = [], [], {}
    if not smoke:
        rows = [
            {"arm": "updates300", **r}
            for r in read_gzip(Path("results/reacher_revalidation_v1/validation/metrics.csv.gz"))
        ]
        import csv

        with Path("results/reacher_revalidation_v1/validation/support_samples.csv").open(
            newline=""
        ) as handle:
            supports = [{"arm": "updates300", **r} for r in csv.DictReader(handle)]
        rows, supports = numeric_records(rows), numeric_records(supports)
    for seed in [0] if smoke else protocol["seeds"]:
        models, prefix, metadata = train_budget(
            dataset,
            config,
            seed,
            base / "training" / f"seed_{seed}",
            None if smoke else Path(f"outputs/reacher_pilot_v1/seed_{seed}"),
        )
        training[str(seed)] = {"prefix": prefix, "metadata": metadata}
        current, identities = evaluate(
            models,
            datasets,
            tasks,
            protocol,
            seed,
            "updates1500",
            "validation",
            output,
            deadline,
            smoke=smoke,
        )
        rows.extend(current)
        supports.extend(identities)
    assert lock == historical_lock(protocol) and code == code_hashes()
    meta.update(
        training=training,
        elapsed_seconds=time.monotonic() - started,
        reused_baseline_validation_records=0 if smoke else 7344,
        training_hashes=tree_hashes(base / "training"),
    )
    cells = archive_evaluation(rows, supports, output, archive, meta)
    choices, scores = select_arms(cells, protocol)
    if not smoke:
        old = pinned_json(
            protocol["reference_commit"],
            "results/reacher_revalidation_v1/validation/selection_seal.json",
        )
        assert choices["updates300"] == old["choices"]
    write_csv(archive / "candidate_scores.csv", scores)
    save_json(archive / "training_metadata.json", training)
    for path in (base / "training").glob("seed_*/*_training.jsonl"):
        (archive / f"{path.parent.name}_{path.name}").write_bytes(path.read_bytes())
    save_json(
        archive / "selection_seal.json",
        {
            "protocol": protocol,
            "choices": choices,
            "historical_lock": lock,
            "code_hashes": code,
            "training_hashes": meta["training_hashes"],
            "archive_hashes": tree_hashes(archive),
            "source_commit": meta["git_commit"],
        },
    )
    print(json.dumps({"choices": choices, "elapsed_seconds": meta["elapsed_seconds"]}), flush=True)


def run_test(protocol):
    meta = provenance(protocol, {}, torch.device("cpu"))
    if meta["git_dirty"]:
        raise ValueError("Test requires a committed selection and clean source")
    seal = verify_selection(protocol)
    audit_new_pairs(protocol["test_tasks"])
    output, archive = ROOT / "test", ARCHIVE / "test"
    for directory in (output, archive):
        directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    meta.update(
        code_hashes=code_hashes(),
        selection_seal=seal,
        interpretation="Independent fresh-task test of training budget and validation-selected adaptation",
    )
    save_json(output / "provenance.json", {**meta, "status": "running"})
    datasets, manifests = [], []
    for collection, seed in enumerate(protocol["test_collection_seeds"]):
        tasks, manifest = collect_tasks(
            protocol["test_tasks"],
            protocol["data"],
            seed,
            Path(f"data/reacher_budget_v1/test/collection_{collection}"),
            deadline,
        )
        datasets.append(tasks)
        manifests.append(manifest)
    data_root = Path("data/reacher_budget_v1/test")
    data_hashes = tree_hashes(data_root)
    rows, supports = [], []
    config = training_config(protocol)
    for arm, root in (
        ("updates300", Path("outputs/reacher_pilot_v1")),
        ("updates1500", ROOT / "training"),
    ):
        for seed in protocol["seeds"]:
            models = load_models(root / f"seed_{seed}", config, torch.device("cpu"))
            current, identities = evaluate(
                models,
                datasets,
                protocol["test_tasks"],
                protocol,
                seed,
                arm,
                "test",
                output,
                deadline,
                seal["choices"],
            )
            rows.extend(current)
            supports.extend(identities)
    assert seal == verify_selection(protocol) and data_hashes == tree_hashes(data_root)
    meta.update(
        manifests=manifests, data_hashes=data_hashes, elapsed_seconds=time.monotonic() - started
    )
    archive_evaluation(rows, supports, output, archive, meta)
    print(
        json.dumps({"test_records": len(rows), "elapsed_seconds": meta["elapsed_seconds"]}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train-validate", "test"))
    args = parser.parse_args()
    protocol = json.loads(Path("configs/reacher_budget.json").read_text())
    validate_protocol(protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "test":
        run_test(protocol)
    else:
        run_training(protocol, args.stage == "smoke")


if __name__ == "__main__":
    main()
