"""Long-rollout diagnostics on one matched start per disjoint query episode."""

from collections import OrderedDict

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt
from .evaluation import support_batch


@torch.no_grad()
def episode_errors(model, parameters, task, support_episodes, horizons, persistence=False):
    states = task["states"][support_episodes:]
    actions = task["actions"][support_episodes:]
    predictions = states[:, 0].clone()
    result = {}
    for step in range(1, max(horizons) + 1):
        if not persistence:
            predictions = functional_call(model, parameters, (predictions, actions[:, step - 1]))
        if step in horizons:
            result[step] = (
                ((predictions - states[:, step]) / model.state_std).square().mean(-1).cpu().tolist()
            )
    return result


def describe_errors(errors, threshold):
    values = np.asarray(errors, dtype=np.float64)
    nonfinite = int(np.count_nonzero(~np.isfinite(values)))
    return {
        "nmse": float(np.mean(values)) if not nonfinite else float("inf"),
        "median_nmse": float(np.median(values)) if not nonfinite else float("inf"),
        "p95_nmse": float(np.quantile(values, 0.95)) if not nonfinite else float("inf"),
        "max_nmse": float(np.max(values)) if not nonfinite else float("inf"),
        "episodes": len(values),
        "nonfinite_episodes": nonfinite,
        "episodes_above_threshold": int(
            np.count_nonzero((values > threshold) | ~np.isfinite(values))
        ),
        "threshold": threshold,
    }


def evaluate_stability(models, dataset, config, seed, settings):
    protocol = config["stability"]
    support_episodes = config["data"]["support_episodes"]
    rows, details = [], []
    sources = {
        "persistence": "pretrained",
        "frozen": "pretrained",
        "finetune": "pretrained",
        "maml_frozen": "maml",
        "maml": "maml",
        "random_init": "random_init",
    }
    for split in ("test_id", "test_composition", "test_ood"):
        for index, task in enumerate(dataset[split]):
            batch = support_batch(
                task,
                support_episodes,
                protocol["budget"],
                config["evaluation"]["support_seed"] + index,
            )
            for method, source in sources.items():
                model = models[source]
                if method in ("persistence", "frozen", "maml_frozen"):
                    parameters = OrderedDict(model.named_parameters())
                else:
                    chosen = settings[source]["selected"]
                    parameters = adapt(model, batch, chosen["learning_rate"], chosen["steps"])
                errors = episode_errors(
                    model,
                    parameters,
                    task,
                    support_episodes,
                    protocol["horizons"],
                    method == "persistence",
                )
                for horizon, values in errors.items():
                    identity = {
                        "seed": seed,
                        "split": split,
                        "environment": task["id"],
                        "method": method,
                        "support_budget": protocol["budget"],
                        "horizon": horizon,
                    }
                    rows.append(
                        {**identity, **describe_errors(values, protocol["error_threshold"])}
                    )
                    details.append({**identity, "episode_errors": values})
    return rows, details
