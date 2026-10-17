"""Trajectory collection, leakage-safe partitions, and train-only normalization."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import config_hash
from .environments import make_environment, observation_vector


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(config: dict, destination: Path) -> dict:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty dataset: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    data_config = config["data"]
    manifest = {
        "schema_version": 1,
        "config_hash": config_hash(config),
        "collection_seed": data_config["seed"],
        "state_representation": "Flattened official observations in insertion order",
        "policy": "Uniform actions held for a fixed number of control steps",
        "support_episodes": data_config["support_episodes"],
        "files": [],
    }
    for index, (split, specification) in enumerate(
        (split, item) for split, items in config["environments"].items() for item in items
    ):
        states, actions, rewards, seeds = [], [], [], []
        for episode in range(data_config["episodes_per_environment"]):
            seed = data_config["seed"] + index * 10000 + episode
            rng = np.random.default_rng(seed)
            env = make_environment(config["domain"], config["task"], specification, seed)
            try:
                time_step = env.reset()
                episode_states = [observation_vector(time_step)]
                episode_actions, episode_rewards = [], []
                action_spec = env.action_spec()
                for step in range(data_config["steps"]):
                    if step % data_config["action_hold"] == 0:
                        action = rng.uniform(action_spec.minimum, action_spec.maximum)
                    time_step = env.step(action)
                    episode_actions.append(action.copy())
                    episode_states.append(observation_vector(time_step))
                    episode_rewards.append(time_step.reward)
                    if time_step.last() and step + 1 < data_config["steps"]:
                        raise ValueError(
                            "Episode terminated before the configured trajectory length"
                        )
                states.append(episode_states)
                actions.append(episode_actions)
                rewards.append(episode_rewards)
                seeds.append(seed)
            finally:
                env.close()
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("Nonfinite simulator data")
        path = destination / f"{specification['id']}.npz"
        np.savez_compressed(
            path,
            states=states,
            actions=actions,
            rewards=np.asarray(rewards, dtype=np.float32),
            episode_seeds=np.asarray(seeds, dtype=np.int64),
        )
        manifest["files"].append(
            {
                **specification,
                "split": split,
                "path": path.name,
                "sha256": file_hash(path),
                "state_shape": list(states.shape),
                "action_shape": list(actions.shape),
                "state_min": states.min(axis=(0, 1)).tolist(),
                "state_max": states.max(axis=(0, 1)).tolist(),
                "mean_reward": float(np.mean(rewards)),
            }
        )
        print(f"Collected {split}/{specification['id']}: {states.shape}", flush=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dataset(directory: Path, config: dict, device: torch.device) -> tuple[dict, dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config_hash"] != config_hash(config):
        raise ValueError("Dataset configuration hash mismatch")
    result = {key: [] for key in config["environments"]}
    for record in manifest["files"]:
        path = directory / record["path"]
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            result[record["split"]].append(
                {
                    "id": record["id"],
                    "states": torch.as_tensor(archive["states"], device=device),
                    "actions": torch.as_tensor(archive["actions"], device=device),
                }
            )
    return result, manifest


def transitions(task: dict, start: int, stop: int) -> tuple[torch.Tensor, ...]:
    states, actions = task["states"][start:stop], task["actions"][start:stop]
    return (
        states[:, :-1].flatten(0, 1),
        actions.flatten(0, 1),
        states[:, 1:].flatten(0, 1),
    )


def fit_normalization(training_tasks: list[dict]) -> dict[str, torch.Tensor]:
    batches = [transitions(task, 0, len(task["states"])) for task in training_tasks]
    states = torch.cat([batch[0] for batch in batches])
    deltas = torch.cat([batch[2] - batch[0] for batch in batches])
    return {
        "state_mean": states.mean(0),
        "state_std": states.std(0, unbiased=False).clamp_min(1e-3),
        "delta_mean": deltas.mean(0),
        "delta_std": deltas.std(0, unbiased=False).clamp_min(1e-3),
    }


def sample_batch(batch: tuple, count: int, rng: np.random.Generator) -> tuple:
    indices = rng.choice(len(batch[0]), size=count, replace=False)
    return tuple(value[indices] for value in batch)
