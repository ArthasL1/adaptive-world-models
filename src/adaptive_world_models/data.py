"""Trajectory collection, leakage-safe partitions, and train-only normalization."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import config_hash, dataset_hash
from .environments import make_environment, observation_vector, reset_episode


def coverage(states: np.ndarray) -> dict:
    """Describe visited transition inputs; repeated terminal states are excluded."""
    inputs = states[:, :-1].reshape(-1, states.shape[-1])
    angles = np.arctan2(inputs[:, 2], inputs[:, 1])
    counts, _ = np.histogram(angles, bins=np.linspace(-np.pi, np.pi, 13))
    return {
        "transitions": len(inputs),
        "angle_bin_counts": counts.tolist(),
        "occupied_angle_bins_of_12": int(np.count_nonzero(counts)),
        "upright_fraction_cos_gt_0_8": float(np.mean(inputs[:, 1] > 0.8)),
        "upper_half_fraction": float(np.mean(inputs[:, 1] > 0)),
        "cart_boundary_fraction_abs_x_gt_1_7": float(np.mean(np.abs(inputs[:, 0]) > 1.7)),
        "state_min": inputs.min(0).tolist(),
        "state_max": inputs.max(0).tolist(),
    }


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
        "schema_version": 2,
        "config_hash": config_hash(config),
        "dataset_hash": dataset_hash(config),
        "collection_seed": data_config["seed"],
        "state_representation": "Flattened official observations in insertion order",
        "policy": "Uniform actions held for a fixed number of control steps",
        "reset_mode": data_config.get("reset_mode", "official"),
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
                time_step = reset_episode(env, data_config, episode, seed)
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
                "coverage_support": coverage(states[: data_config["support_episodes"]]),
                "coverage_query": coverage(states[data_config["support_episodes"] :]),
            }
        )
        print(f"Collected {split}/{specification['id']}: {states.shape}", flush=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dataset(directory: Path, config: dict, device: torch.device) -> tuple[dict, dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = dataset_hash(config) if "dataset_hash" in manifest else config_hash(config)
    if manifest.get("dataset_hash", manifest["config_hash"]) != expected:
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


def sequence_pool(task: dict, start: int, stop: int, horizon: int) -> tuple:
    """One anchor per transition; truncate at episode ends without crossing partitions.

    The flattened anchor ordering matches ``transitions`` exactly. Padded values
    are excluded by the mask and must never enter a loss or autoregressive step.
    """
    states, actions = task["states"][start:stop], task["actions"][start:stop]
    steps = actions.shape[1]
    if not 1 <= horizon <= steps:
        raise ValueError("Sequence horizon must fit within an episode")
    indices = torch.arange(steps, device=states.device)[:, None] + torch.arange(
        horizon + 1, device=states.device
    )
    valid = indices[:, :-1] < steps
    return (
        states[:, indices.clamp_max(steps)].flatten(0, 1),
        actions[:, indices[:, :-1].clamp_max(steps - 1)].flatten(0, 1),
        valid.repeat(len(states), 1),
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


def sample_batch(batch: tuple, count: int, rng: np.random.Generator, nested=False) -> tuple:
    if count > len(batch[0]):
        raise ValueError("Sample count exceeds the transition pool")
    indices = (
        rng.permutation(len(batch[0]))[:count]
        if nested
        else rng.choice(len(batch[0]), size=count, replace=False)
    )
    return tuple(value[indices] for value in batch)
