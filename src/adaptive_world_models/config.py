"""Configuration loading and dataset protocol validation."""

import hashlib
import json
from pathlib import Path


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def dataset_hash(config: dict) -> str:
    """Identify collection inputs independently of training and evaluation settings."""
    return config_hash(
        {
            "domain": config["domain"],
            "task": config["task"],
            "data": config["data"],
            # Collection seeds depend on environment traversal order.
            "environments": list(config["environments"].items()),
        }
    )


def validate_config(config: dict) -> None:
    seen_ids, seen_parameters = set(), set()
    required = {"train", "validation", "test_id", "test_composition", "test_ood"}
    if set(config["environments"]) != required:
        raise ValueError(f"Expected exactly these environment splits: {sorted(required)}")
    for split, environments in config["environments"].items():
        if not environments:
            raise ValueError(f"Empty environment split: {split}")
        for environment in environments:
            identifier = environment["id"]
            parameters = (environment["actuator_scale"], environment["damping_addition"])
            if identifier in seen_ids or parameters in seen_parameters:
                raise ValueError("Environment identifiers and parameter pairs must be disjoint")
            if parameters[0] <= 0 or parameters[1] < 0:
                raise ValueError("Actuator scale must be positive and added damping nonnegative")
            seen_ids.add(identifier)
            seen_parameters.add(parameters)
    data = config["data"]
    reset_mode = data.get("reset_mode", "official")
    if reset_mode not in ("official", "stratified"):
        raise ValueError("Unknown reset mode")
    if reset_mode == "stratified":
        if config["domain"] != "cartpole" or config["task"] != "swingup":
            raise ValueError("Stratified resets are defined only for cartpole/swingup")
        if (
            data["support_episodes"] % 4
            or (data["episodes_per_environment"] - data["support_episodes"]) % 4
        ):
            raise ValueError("Each partition must contain a multiple of four angle strata")
    if not 0 < data["support_episodes"] < data["episodes_per_environment"]:
        raise ValueError("Both support and query episodes are required")
    if max(config["evaluation"]["budgets"]) > data["support_episodes"] * data["steps"]:
        raise ValueError("A support budget exceeds the available transitions")
    if max(config["evaluation"]["horizons"]) > data["steps"]:
        raise ValueError("A rollout horizon exceeds the trajectory length")
    if min(config["evaluation"]["budgets"]) < 1:
        raise ValueError("Support budgets must be positive")
    if objective := config["training"].get("outer_objective"):
        if objective["mode"] not in ("single_step", "teacher_forced", "open_loop"):
            raise ValueError("Unknown outer objective mode")
        if (
            not isinstance(objective["horizon"], int)
            or not 1 <= objective["horizon"] <= data["steps"]
        ):
            raise ValueError("Invalid outer objective horizon")
        if objective["mode"] == "single_step" and objective["horizon"] != 1:
            raise ValueError("Single-step outer objective requires horizon 1")
    if selection := config.get("checkpoint_selection"):
        if not 1 <= selection["horizon"] <= selection["window_horizon"] <= data["steps"]:
            raise ValueError("Invalid checkpoint prediction/window horizon")
        if selection["learning_rate"] <= 0 or selection["steps"] < 0:
            raise ValueError("Invalid checkpoint adaptation settings")
    if stability := config.get("stability"):
        if max(stability["horizons"]) > data["steps"]:
            raise ValueError("Stability horizon exceeds the query trajectory")
        if stability["budget"] > data["support_episodes"] * data["steps"]:
            raise ValueError("Stability support budget exceeds the available transitions")


def load_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config
