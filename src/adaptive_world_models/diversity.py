"""Fixed-data source diversity with paired reset/action streams and task strata."""

import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt, prediction_loss
from .config import config_hash
from .context_run import balanced_score, validation_cases
from .data import coverage, file_hash, fit_normalization, sample_batch, transitions
from .environments import make_environment, observation_vector, reset_episode
from .evaluation import rollout_errors
from .models import DynamicsModel
from .revalidation import save_json
from .training import state_hash

CONDITIONS = ("tasks9", "tasks25")


def source_layout(protocol, condition):
    """Keep nine equally weighted parent strata; split eight into three subtasks."""
    rows = []
    for parent, family in enumerate(protocol["source_families"]):
        children = family["children"] if condition == "tasks25" else family["children"][:1]
        for child, specification in enumerate(children):
            if condition == "tasks9" or parent == 0:
                slots, support_episodes = list(range(24)), 12
            else:
                slots = list(range(child * 4, child * 4 + 4))
                slots += list(range(12 + child * 4, 16 + child * 4))
                support_episodes = 4
            rows.append(
                {
                    "id": f"source_p{parent}_c{child}",
                    "parent": parent,
                    "child": child,
                    **specification,
                    "slots": slots,
                    "support_episodes": support_episodes,
                }
            )
    return rows


def validate_protocol(protocol, original):
    assert protocol["conditions"] == list(CONDITIONS)
    assert len(protocol["source_families"]) == 9
    anchors = original["environments"]["train"]
    for i, family in enumerate(protocol["source_families"]):
        assert len(family["children"]) == (1 if i == 0 else 3)
        anchor = family["children"][0]
        for key in ("actuator_scale", "damping_addition"):
            assert anchor[key] == anchors[i][key]
        for child in family["children"]:
            gain, damping = child["actuator_scale"], child["damping_addition"]
            assert 0.6 <= gain <= 1.4 and 0 <= damping <= 0.2
            assert gain == 1.0 or damping == 0.05
    source_pairs = set()
    weighted_means = []
    for condition in CONDITIONS:
        rows = source_layout(protocol, condition)
        assert len(rows) == (9 if condition == "tasks9" else 25)
        assert sum(len(r["slots"]) * 50 for r in rows) == 10800
        assert sum(r["support_episodes"] * 50 for r in rows) == 5400
        for parent in range(9):
            slots = [slot for r in rows if r["parent"] == parent for slot in r["slots"]]
            assert sorted(slots) == list(range(24))
        weighted_means.append(
            [
                sum(r[k] * len(r["slots"]) for r in rows) / 216
                for k in ("actuator_scale", "damping_addition")
            ]
        )
        source_pairs.update((r["actuator_scale"], r["damping_addition"]) for r in rows)
    assert np.allclose(*weighted_means, atol=1e-12, rtol=0)
    targets = set()
    for role in ("validation", "test"):
        for group in protocol[f"{role}_environments"].values():
            for task in group:
                pair = (task["actuator_scale"], task["damping_addition"])
                assert pair not in source_pairs and pair not in targets
                targets.add(pair)
    assert protocol["training"] == original["training"]
    assert protocol["adaptation"] == {"learning_rate": 0.1, "steps": 20}


def historical_audit(streams, pairs=()):
    """Read explicit source episode seeds when supplied, legacy formula otherwise."""
    records = {}
    for path in sorted(Path("data").rglob("manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "collection_seed" not in manifest:
            continue
        old_seeds = set()
        for i, record in enumerate(manifest["files"]):
            old_seeds.update(
                record.get(
                    "episode_seeds",
                    [
                        manifest["collection_seed"] + i * 10000 + j
                        for j in range(record["state_shape"][0])
                    ],
                )
            )
        if streams & old_seeds:
            raise ValueError(f"Historical trajectory stream reused: {path}")
        old_pairs = {(r["actuator_scale"], r["damping_addition"]) for r in manifest["files"]}
        if set(pairs) & old_pairs:
            raise ValueError(f"Historical target pair reused: {path}")
        records[path.as_posix()] = file_hash(path)
    return records


def simulate_episode(specification, seed, slot, original):
    env = make_environment(original["domain"], original["task"], specification, seed)
    rng = np.random.default_rng(seed)
    try:
        step = reset_episode(env, original["data"], slot, seed)
        states, actions = [observation_vector(step)], []
        action_spec = env.action_spec()
        for t in range(50):
            if t % original["data"]["action_hold"] == 0:
                action = rng.uniform(action_spec.minimum, action_spec.maximum)
            step = env.step(action)
            states.append(observation_vector(step))
            actions.append(action.copy())
            if step.last() and t != 49:
                raise ValueError("Early source episode termination")
        return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)
    finally:
        env.close()


def collect_sources(protocol, original, directory):
    if directory.exists():
        raise FileExistsError(directory)
    seed = protocol["source_collection_seed"]
    streams = {seed + p * 10000 + slot for p in range(9) for slot in range(24)}
    history = historical_audit(streams)
    # The 4,400 common source transitions are simulated once and reused exactly.
    common, manifests = {}, {}
    for condition in CONDITIONS:
        destination = directory / condition
        destination.mkdir(parents=True)
        manifest = {
            "schema_version": 3,
            "condition": condition,
            "collection_seed": seed,
            "protocol_hash": config_hash(protocol),
            "episodes": 216,
            "steps": 50,
            "transitions": 10800,
            "support_transitions": 5400,
            "query_transitions": 5400,
            "explicit_episode_seeds": True,
            "files": [],
        }
        for specification in source_layout(protocol, condition):
            states, actions, seeds = [], [], []
            parent, child = specification["parent"], specification["child"]
            for slot in specification["slots"]:
                episode_seed = seed + parent * 10000 + slot
                if condition == "tasks25" and child == 0:
                    state, action = common[parent, slot]
                else:
                    state, action = simulate_episode(specification, episode_seed, slot, original)
                    if condition == "tasks9":
                        common[parent, slot] = state, action
                states.append(state)
                actions.append(action)
                seeds.append(episode_seed)
            states, actions = np.stack(states), np.stack(actions)
            if not np.isfinite(states).all() or not np.isfinite(actions).all():
                raise FloatingPointError("Nonfinite source data")
            path = destination / f"{specification['id']}.npz"
            np.savez_compressed(path, states=states, actions=actions, episode_seeds=np.array(seeds))
            count = specification["support_episodes"]
            manifest["files"].append(
                {
                    **specification,
                    "path": path.name,
                    "sha256": file_hash(path),
                    "state_shape": list(states.shape),
                    "episode_seeds": seeds,
                    "coverage_support": coverage(states[:count]),
                    "coverage_query": coverage(states[count:]),
                }
            )
        save_json(destination / "manifest.json", manifest)
        manifests[condition] = manifest
        print(
            f"Collected {condition}: {len(manifest['files'])} tasks, 10800 transitions", flush=True
        )
    return manifests, history


def load_sources(directory, protocol):
    datasets = {}
    for condition in CONDITIONS:
        manifest = json.loads((directory / condition / "manifest.json").read_text())
        if manifest["protocol_hash"] != config_hash(protocol):
            raise ValueError("Source protocol changed")
        tasks = []
        for record in manifest["files"]:
            path = directory / condition / record["path"]
            if file_hash(path) != record["sha256"]:
                raise ValueError("Source data changed")
            with np.load(path, allow_pickle=False) as arrays:
                if arrays["episode_seeds"].tolist() != record["episode_seeds"]:
                    raise ValueError("Source episode identity changed")
                tasks.append(
                    {
                        **{k: record[k] for k in ("id", "parent", "child", "support_episodes")},
                        "states": torch.from_numpy(arrays["states"]),
                        "actions": torch.from_numpy(arrays["actions"]),
                    }
                )
        datasets[condition] = tasks
    return datasets


def verify_source_pairing(datasets):
    checked = 0
    for high in datasets["tasks25"]:
        low = next(t for t in datasets["tasks9"] if t["parent"] == high["parent"])
        child = high["child"]
        slots = (
            list(range(24))
            if high["parent"] == 0
            else (
                list(range(child * 4, child * 4 + 4)) + list(range(12 + child * 4, 16 + child * 4))
            )
        )
        if not torch.equal(low["actions"][slots], high["actions"]):
            raise ValueError("Paired source action streams differ")
        if not torch.equal(low["states"][slots, 0], high["states"][:, 0]):
            raise ValueError("Paired source initial states differ")
        checked += high["actions"].numel()
    assert checked == 10800
    return checked


def common_normalization(datasets):
    common = []
    for low in datasets["tasks9"]:
        high = next(
            t for t in datasets["tasks25"] if t["parent"] == low["parent"] and t["child"] == 0
        )
        slots = list(range(24)) if low["parent"] == 0 else list(range(4)) + list(range(12, 16))
        for key in ("states", "actions"):
            if not torch.equal(low[key][slots], high[key]):
                raise ValueError("Shared calibration transitions differ")
        common.append(high)
    assert sum(len(t["actions"]) * t["actions"].shape[1] for t in common) == 4400
    return fit_normalization(common)


def task_schedule(seed, iteration, batch_size):
    rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, 9021]))
    parents = rng.choice(9, batch_size, replace=False)
    children = rng.integers(3, size=batch_size)
    return [(int(p), 0 if p == 0 else int(c)) for p, c in zip(parents, children, strict=True)]


def sample_source(task, method, settings, seed, iteration):
    rng = np.random.default_rng(np.random.SeedSequence([seed, iteration, task["parent"], 42017]))
    cutoff = task["support_episodes"]
    if method == "maml":
        support = sample_batch(
            transitions(task, 0, cutoff),
            settings["support_size"],
            rng,
            nested=settings["nested_support"],
        )
        query = sample_batch(
            transitions(task, cutoff, len(task["states"])), settings["query_size"], rng
        )
        return support, query
    return None, sample_batch(
        transitions(task, 0, len(task["states"])), settings["pooled_batch_size"], rng
    )


def selection_score(model, cases, adaptation):
    rows = []
    for split, task, pool, batch in cases:
        parameters = adapt(model, batch, **adaptation)
        score = rollout_errors(model, parameters, task, 4, [10], 20, window_horizon=20)[10]
        rows.append({"split": split, "environment": task["id"], "pool": pool, "h10_nmse": score})
    return balanced_score(rows), rows


def train_condition(tasks, normalization, validation, protocol, condition, seed, output, deadline):
    torch.manual_seed(seed)
    initial = DynamicsModel(5, 1, 64, normalization)
    settings = protocol["training"]
    cases = validation_cases(validation, protocol)
    task_lookup = {(t["parent"], t["child"]): t for t in tasks}
    output.mkdir(parents=True)
    records = []
    for method in ("pretrained", "maml"):
        model = copy.deepcopy(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
        best, best_state, best_iteration = float("inf"), None, None
        started = time.monotonic()
        schedule_digest, data_digest = hashlib.sha256(), hashlib.sha256()
        with (output / f"{method}_training.jsonl").open("w", encoding="utf-8") as log:
            for iteration in range(1, settings["iterations"] + 1):
                if time.monotonic() > deadline:
                    raise TimeoutError("Diversity training exceeded stage budget")
                optimizer.zero_grad()
                schedule = task_schedule(seed, iteration, settings["meta_batch_size"])
                losses = []
                for parent, child in schedule:
                    schedule_digest.update(bytes((parent, child)))
                    task = task_lookup[parent, child if condition == "tasks25" else 0]
                    support, query = sample_source(task, method, settings, seed, iteration)
                    for tensor in (*support, *query) if support is not None else query:
                        data_digest.update(tensor.numpy().tobytes())
                    parameters = (
                        adapt(
                            model,
                            support,
                            settings["inner_lr"],
                            settings["inner_steps"],
                            create_graph=True,
                        )
                        if method == "maml"
                        else OrderedDict(model.named_parameters())
                    )
                    loss = prediction_loss(model, parameters, query)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite diversity training loss")
                    (loss / len(schedule)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if (
                    iteration % settings["validate_every"] == 0
                    or iteration == settings["iterations"]
                ):
                    score, values = selection_score(model, cases, protocol["adaptation"])
                    record = {
                        "iteration": iteration,
                        "loss": float(np.mean(losses)),
                        "validation_h10_nmse": score,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    records.extend(
                        {
                            "condition": condition,
                            "seed": seed,
                            "method": method,
                            "iteration": iteration,
                            **r,
                        }
                        for r in values
                    )
                    if score < best:
                        best, best_iteration, best_state = (
                            score,
                            iteration,
                            copy.deepcopy(model.state_dict()),
                        )
                    if iteration % 250 == 0 or iteration == settings["iterations"]:
                        print(
                            f"{condition} {method} seed={seed} step={iteration} H10={score:.6f}",
                            flush=True,
                        )
        if best_state is None:
            raise FloatingPointError("No valid diversity checkpoint")
        torch.save(
            {
                "state_dict": best_state,
                "seed": seed,
                "condition": condition,
                "method": method,
                "best_iteration": best_iteration,
                "validation_score": best,
                "elapsed_seconds": time.monotonic() - started,
                "initial_state_sha256": state_hash(initial.state_dict()),
                "normalization_sha256": state_hash(normalization),
                "final_state_sha256": state_hash(model.state_dict()),
                "selected_state_sha256": state_hash(best_state),
                "task_schedule_sha256": schedule_digest.hexdigest(),
                "sample_stream_sha256": data_digest.hexdigest(),
                "source_transition_draws": settings["iterations"]
                * settings["meta_batch_size"]
                * (
                    settings["support_size"] + settings["query_size"]
                    if method == "maml"
                    else settings["pooled_batch_size"]
                ),
                "outer_target_terms": settings["iterations"]
                * settings["meta_batch_size"]
                * (settings["query_size"] if method == "maml" else settings["pooled_batch_size"]),
                "unique_source_transitions": 10800,
                "parameter_count": 4933,
            },
            output / f"{method}.pt",
        )
    torch.save({"state_dict": initial.state_dict(), "seed": seed}, output / "random_init.pt")
    return records
