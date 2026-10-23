"""Validation-only DMC Reacher transfer pilot with two hidden actuator gains."""

import argparse
import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from dm_control import suite
from torch.func import functional_call

from .adaptation import adapt
from .cli import provenance
from .data import file_hash
from .diversity import historical_audit
from .evaluation import support_batch
from .replication import checkpoint_lock, pinned_json, write_csv
from .revalidation import code_hashes, save_json
from .training import state_hash, train

STATE_NAMES = (
    "shoulder_cos",
    "shoulder_sin",
    "wrist_cos",
    "wrist_sin",
    "shoulder_velocity",
    "wrist_velocity",
)


def make_reacher(specification, seed):
    env = suite.load("reacher", "easy", task_kwargs={"random": seed})
    assert env.physics.model.nq == 2 and env.physics.model.nv == 2
    for joint in ("shoulder", "wrist"):
        scale = specification[f"{joint}_scale"]
        if not np.isfinite(scale) or scale <= 0:
            env.close()
            raise ValueError("Actuator gain must be positive and finite")
        env.physics.named.model.actuator_gear[joint][:] *= scale
    env.physics.forward()
    return env


def joint_state(physics):
    angles = physics.data.qpos
    return np.array(
        [
            np.cos(angles[0]),
            np.sin(angles[0]),
            np.cos(angles[1]),
            np.sin(angles[1]),
            *physics.data.qvel,
        ],
        dtype=np.float32,
    )


def validate_protocol(protocol):
    pairs, identifiers = set(), set()
    for role in ("source_tasks", "validation_tasks"):
        for task in protocol[role]:
            pair = (task["shoulder_scale"], task["wrist_scale"])
            if pair in pairs or task["id"] in identifiers or min(pair) <= 0:
                raise ValueError("Invalid or overlapping Reacher tasks")
            pairs.add(pair)
            identifiers.add(task["id"])
    assert len(protocol["source_tasks"]) == 9 and len(protocol["validation_tasks"]) == 6
    assert protocol["training"]["seeds"] == [0, 1, 2]
    assert protocol["training"]["iterations"] == 300
    assert protocol["data"]["support_episodes"] == 4
    assert protocol["data"]["episodes_per_environment"] == 12
    assert protocol["data"]["steps"] == 100
    assert (
        protocol["training"]["pooled_batch_size"]
        == protocol["training"]["support_size"] + protocol["training"]["query_size"]
    )


def collect_tasks(tasks, data_config, seed, directory, deadline):
    if directory.exists():
        raise FileExistsError(directory)
    current = {seed + i * 10000 + e for i in range(len(tasks)) for e in range(12)}
    history = historical_audit(current)
    for path in sorted(Path("data").rglob("manifest_reacher.json")):
        previous = json.loads(path.read_text())
        used = {s for item in previous["files"] for s in item["episode_seeds"]}
        if used & current:
            raise ValueError("Reacher episode stream reused")
        history[path.as_posix()] = file_hash(path)
    directory.mkdir(parents=True)
    dataset, records = [], []
    for index, specification in enumerate(tasks):
        states, actions, seeds = [], [], []
        for episode in range(12):
            if time.monotonic() > deadline:
                raise TimeoutError("Reacher collection deadline exceeded")
            episode_seed = seed + index * 10000 + episode
            rng = np.random.default_rng(episode_seed)
            env = make_reacher(specification, episode_seed)
            try:
                env.reset()
                current_states, current_actions = [joint_state(env.physics)], []
                for step in range(100):
                    if step % data_config["action_hold"] == 0:
                        bounds = env.action_spec()
                        action = rng.uniform(bounds.minimum, bounds.maximum)
                    transition = env.step(action)
                    current_states.append(joint_state(env.physics))
                    current_actions.append(action.copy())
                    if transition.last() and step != 99:
                        raise ValueError("Early Reacher episode termination")
                states.append(current_states)
                actions.append(current_actions)
                seeds.append(episode_seed)
            finally:
                env.close()
        states, actions = (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
        )
        assert states.shape == (12, 101, 6) and actions.shape == (12, 100, 2)
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        for start in (0, 2):
            np.testing.assert_allclose((states[..., start : start + 2] ** 2).sum(-1), 1, atol=2e-7)
        path = directory / (specification["id"] + ".npz")
        np.savez_compressed(path, states=states, actions=actions, episode_seeds=seeds)
        dataset.append(
            {
                "id": specification["id"],
                "states": torch.from_numpy(states),
                "actions": torch.from_numpy(actions),
            }
        )
        records.append(
            {
                **specification,
                "sha256": file_hash(path),
                "path": path.name,
                "episode_seeds": seeds,
                "state_shape": list(states.shape),
                "state_min": states.min((0, 1)).tolist(),
                "state_max": states.max((0, 1)).tolist(),
            }
        )
        print(f"Collected Reacher {specification['id']}", flush=True)
    manifest = {
        "domain": "reacher",
        "task": "easy",
        "schema_version": 1,
        "collection_seed": seed,
        "state_names": STATE_NAMES,
        "support_episodes": 4,
        "reset": "official",
        "target_geometry": "Official randomized goal, excluded from joint dynamics state",
        "historical_data": history,
        "files": records,
    }
    save_json(directory / "manifest_reacher.json", manifest)
    return dataset, manifest


@torch.no_grad()
def prediction_errors(model, parameters, states, actions):
    recursive = states[:, 0].clone()
    local, errors = [], []
    for step in range(actions.shape[1]):
        teacher = functional_call(model, parameters, (states[:, step], actions[:, step]))
        recursive = functional_call(model, parameters, (recursive, actions[:, step]))
        local.append(((teacher - states[:, step + 1]) / model.state_std).square().mean(-1))
        errors.append(((recursive - states[:, step + 1]) / model.state_std).square().mean(-1))
    values = torch.stack((torch.stack(errors, 1), torch.stack(local, 1)), -1).cpu().numpy()
    assert np.array_equal(values[:, 0, 0], values[:, 0, 1])
    return values


def evaluate(models, datasets, protocol, seed, output, deadline):
    rows, traces, curves, supports = [], [], [], []
    before = {m: state_hash(model.state_dict()) for m, model in models.items()}
    for collection, tasks in enumerate(datasets):
        for index, task in enumerate(tasks):
            for budget in (20, 100):
                sample_seed = (
                    protocol["evaluation"]["support_seed"] + collection * 1000000 + index * 1000
                )
                batch = support_batch(task, 4, budget, sample_seed)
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
                for method in ("maml", "finetune", "maml_frozen", "pooled_frozen"):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Reacher evaluation deadline exceeded")
                    model = models["maml" if method.startswith("maml") else "pretrained"]
                    parameters = (
                        OrderedDict(model.named_parameters())
                        if method.endswith("frozen")
                        else adapt(model, batch, **protocol["adaptation"])
                    )
                    values = prediction_errors(
                        model, parameters, task["states"][4:], task["actions"][4:]
                    )
                    if not np.isfinite(values).all():
                        raise FloatingPointError(
                            "Nonfinite Reacher prediction; preserve failed pilot"
                        )
                    identity = {
                        "seed": seed,
                        "collection": collection,
                        "environment": task["id"],
                        "group": next(
                            t["group"]
                            for t in protocol["validation_tasks"]
                            if t["id"] == task["id"]
                        ),
                        "budget": budget,
                        "method": method,
                    }
                    rows.append(
                        {
                            **identity,
                            "teacher_nmse": float(values[..., 1].mean()),
                            "rollout_auc": float(values[..., 0].mean()),
                            **{
                                f"h{h}_nmse": float(values[:, h - 1, 0].mean())
                                for h in (1, 10, 50, 100)
                            },
                            **{f"episode_h100_{e}": float(values[e, -1, 0]) for e in range(8)},
                        }
                    )
                    for h in range(100):
                        curves.append(
                            {
                                **identity,
                                "step": h + 1,
                                "recursive_nmse": float(values[:, h, 0].mean()),
                                "teacher_nmse": float(values[:, h, 1].mean()),
                            }
                        )
                    traces.append(values)
    assert before == {m: state_hash(model.state_dict()) for m, model in models.items()}
    write_csv(output / f"seed_{seed}_metrics.csv", rows)
    write_csv(output / f"seed_{seed}_curves.csv", curves)
    write_csv(output / f"seed_{seed}_supports.csv", supports)
    np.savez_compressed(output / f"seed_{seed}_traces.npz", terms=np.stack(traces))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/reacher_pilot.json"))
    parser.add_argument("--data", type=Path, default=Path("data/reacher_pilot_v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/reacher_pilot_v1"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = provenance(protocol, {}, torch.device("cpu"))
    if not args.smoke:
        if meta["git_dirty"]:
            raise ValueError("Reacher pilot requires committed clean source")
        gate = pinned_json("HEAD", "results/cartpole_conservative_v1/decision_gate.json")
        assert not gate["maml"]["passed"]
    args.output.mkdir(parents=True, exist_ok=False)
    if args.data.exists():
        raise FileExistsError(args.data)
    started = time.monotonic()
    deadline = started + protocol["timeout_seconds"]
    cartpole_protocol = json.loads(Path("configs/cartpole_conservative.json").read_text())
    prior_lock, execution = checkpoint_lock(cartpole_protocol), code_hashes()
    settings = copy.deepcopy(protocol)
    if args.smoke:
        settings["source_tasks"] = settings["source_tasks"][:4]
        settings["validation_tasks"] = settings["validation_tasks"][::2]
        settings["training"].update(seeds=[0], iterations=2, validate_every=2)
    shift = 100000000 if args.smoke else 0
    meta.update(
        smoke=args.smoke,
        execution_settings=settings,
        code_hashes=execution,
        cartpole_checkpoint_lock=prior_lock,
        interpretation="Validation-only Reacher pipeline pilot; not independent test evidence or a control benchmark.",
    )
    save_json(args.output / "provenance.json", {**meta, "status": "running"})
    source, source_manifest = collect_tasks(
        settings["source_tasks"],
        settings["data"],
        protocol["source_collection_seed"] + shift,
        args.data / "source",
        deadline,
    )
    validation, manifests = [], [source_manifest]
    for collection, collection_seed in enumerate(
        protocol["validation_collection_seeds"][: 1 if args.smoke else 3]
    ):
        dataset, manifest = collect_tasks(
            settings["validation_tasks"],
            settings["data"],
            collection_seed + shift,
            args.data / f"validation_{collection}",
            deadline,
        )
        validation.append(dataset)
        manifests.append(manifest)
    collection_seconds = time.monotonic() - started
    data_hashes = {
        p.relative_to(args.data).as_posix(): file_hash(p)
        for p in sorted(args.data.rglob("*"))
        if p.is_file()
    }
    rows = []
    for seed in settings["training"]["seeds"]:
        if time.monotonic() > deadline:
            raise TimeoutError("Reacher training stage deadline exceeded")
        models = train(
            {"train": source, "validation": validation[0]},
            settings,
            seed,
            args.output / f"seed_{seed}",
            torch.device("cpu"),
        )
        rows.extend(evaluate(models, validation, settings, seed, args.output, deadline))
    write_csv(args.output / "metrics.csv", rows)
    import dm_control.suite.reacher as official

    official_root = Path(official.__file__).parent
    assert prior_lock == checkpoint_lock(cartpole_protocol) and execution == code_hashes()
    assert data_hashes == {
        p.relative_to(args.data).as_posix(): file_hash(p)
        for p in sorted(args.data.rglob("*"))
        if p.is_file()
    }
    save_json(
        args.output / "provenance.json",
        {
            **meta,
            "status": "completed",
            "manifests": manifests,
            "data_hashes": data_hashes,
            "collection_seconds": collection_seconds,
            "elapsed_seconds": time.monotonic() - started,
            "records": len(rows),
            "official_implementation_hashes": {
                name: file_hash(official_root / name) for name in ("reacher.py", "reacher.xml")
            },
            "output_hashes": {
                p.relative_to(args.output).as_posix(): file_hash(p)
                for p in sorted(args.output.rglob("*"))
                if p.is_file() and p.name != "provenance.json"
            },
        },
    )
    print(
        json.dumps({"records": len(rows), "elapsed_seconds": time.monotonic() - started}),
        flush=True,
    )


if __name__ == "__main__":
    main()
