"""Validation-only adaptation selection and strictly open-loop evaluation."""

from collections import OrderedDict

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt
from .data import transitions


def support_batch(task: dict, support_episodes: int, budget: int, seed: int) -> tuple:
    pool = transitions(task, 0, support_episodes)
    # A fixed permutation gives every method identical, nested support sets.
    indices = np.random.default_rng(seed).permutation(len(pool[0]))[:budget]
    return tuple(value[indices] for value in pool)


@torch.no_grad()
def rollout_errors(
    model,
    parameters,
    task: dict,
    support_episodes: int,
    horizons: list,
    stride: int,
    persistence: bool = False,
    window_horizon: int | None = None,
) -> dict[int, float]:
    states = task["states"][support_episodes:]
    actions = task["actions"][support_episodes:]
    maximum = max(horizons)
    window_horizon = maximum if window_horizon is None else window_horizon
    if window_horizon < maximum:
        raise ValueError("Window horizon must cover every prediction horizon")
    starts = list(range(0, actions.shape[1] - window_horizon + 1, stride))
    if not starts:
        raise ValueError("No complete query rollout is available")
    predictions = torch.cat([states[:, start] for start in starts])
    errors = {}
    for step in range(1, maximum + 1):
        action = torch.cat([actions[:, start + step - 1] for start in starts])
        if not persistence:
            predictions = functional_call(model, parameters, (predictions, action))
        if step in horizons:
            targets = torch.cat([states[:, start + step] for start in starts])
            errors[step] = float(((predictions - targets) / model.state_std).square().mean())
    return errors


def checkpoint_score(model, tasks: list[dict], config: dict) -> float:
    errors = []
    selection = config.get("checkpoint_selection")
    for index, task in enumerate(tasks):
        batch = support_batch(
            task,
            config["data"]["support_episodes"],
            config["evaluation"]["validation_budget"],
            1234 + index,
        )
        parameters = adapt(
            model,
            batch,
            selection["learning_rate"] if selection else config["training"]["inner_lr"],
            selection["steps"] if selection else config["training"]["inner_steps"],
        )
        if selection:
            errors.append(
                rollout_errors(
                    model,
                    parameters,
                    task,
                    config["data"]["support_episodes"],
                    [selection["horizon"]],
                    config["evaluation"]["rollout_stride"],
                    window_horizon=selection["window_horizon"],
                )[selection["horizon"]]
            )
            continue
        query = transitions(task, config["data"]["support_episodes"], len(task["states"]))
        with torch.no_grad():
            prediction = functional_call(model, parameters, query[:2])
            errors.append(float(((prediction - query[2]) / model.state_std).square().mean()))
    return float(np.mean(errors))


def select_adaptation(model, validation_tasks: list[dict], config: dict, method=None) -> dict:
    settings = config["evaluation"]
    fixed = settings.get("fixed_adaptation", {}).get(method)
    learning_rates = [fixed["learning_rate"]] if fixed else settings["learning_rates"]
    step_counts = [fixed["steps"]] if fixed else settings["adaptation_steps"]
    scores = []
    for learning_rate in learning_rates:
        for steps in step_counts:
            errors = []
            for index, task in enumerate(validation_tasks):
                support = support_batch(
                    task,
                    config["data"]["support_episodes"],
                    settings["validation_budget"],
                    1234 + index,
                )
                parameters = adapt(model, support, learning_rate, steps)
                errors.append(
                    rollout_errors(
                        model,
                        parameters,
                        task,
                        config["data"]["support_episodes"],
                        [10],
                        settings["rollout_stride"],
                    )[10]
                )
            scores.append(
                {
                    "learning_rate": learning_rate,
                    "steps": steps,
                    "validation_nmse_h10": float(np.mean(errors)),
                }
            )
    finite = [score for score in scores if np.isfinite(score["validation_nmse_h10"])]
    if not finite:
        raise FloatingPointError("All adaptation settings failed on validation data")
    best = min(finite, key=lambda value: value["validation_nmse_h10"])
    return {
        "selected": best,
        "candidates": scores,
        "selection_mode": "fixed_prior_validation_choice" if fixed else "validation_grid",
    }


def evaluate(models: dict, dataset: dict, config: dict, seed: int) -> tuple[list, dict]:
    settings = {
        method: select_adaptation(models[method], dataset["validation"], config, method)
        for method in ("pretrained", "maml", "random_init")
    }
    rows = []
    support_episodes = config["data"]["support_episodes"]
    for split in ("test_id", "test_composition", "test_ood"):
        for index, task in enumerate(dataset[split]):
            for budget in config["evaluation"]["budgets"]:
                support_seed = config["evaluation"].get("support_seed", seed * 1000)
                batch = support_batch(task, support_episodes, budget, support_seed + index)
                for method in (
                    "persistence",
                    "frozen",
                    "finetune",
                    "maml_frozen",
                    "maml",
                    "random_init",
                ):
                    source = {
                        "finetune": "pretrained",
                        "frozen": "pretrained",
                        "persistence": "pretrained",
                        "maml_frozen": "maml",
                    }.get(method, method)
                    model = models[source]
                    selected = settings[source]["selected"]
                    if method in ("frozen", "maml_frozen", "persistence"):
                        parameters = OrderedDict(model.named_parameters())
                        learning_rate, steps = 0.0, 0
                    else:
                        learning_rate, steps = selected["learning_rate"], selected["steps"]
                        parameters = adapt(model, batch, learning_rate, steps)
                    errors = rollout_errors(
                        model,
                        parameters,
                        task,
                        support_episodes,
                        config["evaluation"]["horizons"],
                        config["evaluation"]["rollout_stride"],
                        method == "persistence",
                    )
                    for horizon, error in errors.items():
                        if not np.isfinite(error):
                            raise FloatingPointError(f"Nonfinite test prediction: {method}")
                        rows.append(
                            {
                                "seed": seed,
                                "split": split,
                                "environment": task["id"],
                                "method": method,
                                "support_budget": budget,
                                "horizon": horizon,
                                "nmse": error,
                                "learning_rate": learning_rate,
                                "adaptation_steps": steps,
                            }
                        )
    return rows, settings
