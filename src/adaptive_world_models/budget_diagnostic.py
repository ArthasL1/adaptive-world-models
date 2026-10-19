"""Retrospective support-budget diagnostics without retraining or test selection."""

import argparse
import csv
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .config import load_config
from .data import file_hash, load_dataset, transitions
from .evaluation import rollout_errors, support_batch
from .stability import episode_errors
from .training import load_models


def vector_gradient(loss, parameters):
    return torch.cat(
        [g.detach().flatten() for g in torch.autograd.grad(loss, tuple(parameters.values()))]
    )


def cosine(left, right):
    denominator = left.norm() * right.norm()
    return float(torch.dot(left, right) / denominator) if denominator > 0 else 0.0


def differentiable_query_loss(model, parameters, task, support_episodes, horizon=10):
    """Match the primary H10 cohort (eligibility 20, stride 20), retaining gradients."""
    states, actions = task["states"][support_episodes:], task["actions"][support_episodes:]
    starts = list(range(0, actions.shape[1] - 20 + 1, 20))
    prediction = torch.cat([states[:, start] for start in starts])
    for step in range(horizon):
        action = torch.cat([actions[:, start + step] for start in starts])
        prediction = functional_call(model, parameters, (prediction, action))
    target = torch.cat([states[:, start + horizon] for start in starts])
    return ((prediction - target) / model.state_std).square().mean()


def support_description(support, query, full_gradient, query_gradient, rollout_gradient, model):
    parameters = OrderedDict(model.named_parameters())
    gradient = vector_gradient(prediction_loss(model, parameters, support), parameters)
    angles = torch.atan2(support[0][:, 2], support[0][:, 1]).numpy()
    qangles = torch.atan2(query[0][:, 2], query[0][:, 1]).numpy()
    bins = np.linspace(-np.pi, np.pi, 13)
    a, b = np.histogram(angles, bins)[0], np.histogram(qangles, bins)[0]
    return {
        "support_gradient_norm": float(gradient.norm()),
        "cosine_full_support": cosine(gradient, full_gradient),
        "cosine_query_one_step": cosine(gradient, query_gradient),
        "cosine_query_h10": cosine(gradient, rollout_gradient),
        "angle_histogram_l1_to_query": float(np.abs(a / a.sum() - b / b.sum()).sum()),
        "upright_fraction": float((support[0][:, 1] > 0.8).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/cartpole_multistep_single.json")
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("configs/cartpole_budget_diagnostic.json")
    )
    parser.add_argument("--data", type=Path, default=Path("data/cartpole_coverage_v2"))
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("outputs/cartpole_multistep_single")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    config = load_config(args.config)
    protocol = json.loads(args.protocol.read_text())
    if args.smoke:
        protocol.update(training_seeds=[0], support_resamples=[0], splits=["validation"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, manifest = load_dataset(args.data, config, torch.device("cpu"))
    source = json.loads((args.checkpoints / "provenance.json").read_text())
    assert source["status"] == "completed" and source["config"] == config
    assert source["data_manifest"] == manifest
    record = provenance(config, manifest, torch.device("cpu"))
    record["protocol"] = protocol
    record["checkpoint_source"] = {
        "provenance_sha256": file_hash(args.checkpoints / "provenance.json"),
        "files": {
            str(p.relative_to(args.checkpoints)).replace("\\", "/"): file_hash(p)
            for p in args.checkpoints.glob("seed_*/*.pt")
        },
    }
    record["interpretation"] = (
        "Validation and retrospective development-test diagnostics; no retraining or new deployment selection."
    )
    record["smoke"] = args.smoke
    path = args.output / "provenance.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    started = time.monotonic()
    writer = None
    try:
        with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            for seed in protocol["training_seeds"]:
                models = load_models(args.checkpoints / f"seed_{seed}", config, torch.device("cpu"))
                for method in ("maml", "pretrained"):
                    model = models[method]
                    initial = OrderedDict(model.named_parameters())
                    for split in protocol["splits"]:
                        for index, task in enumerate(dataset[split]):
                            sup_eps = config["data"]["support_episodes"]
                            full_support = transitions(task, 0, sup_eps)
                            query = transitions(task, sup_eps, len(task["states"]))
                            full_gradient = vector_gradient(
                                prediction_loss(model, initial, full_support), initial
                            )
                            query_gradient = vector_gradient(
                                prediction_loss(model, initial, query), initial
                            )
                            rollout_gradient = vector_gradient(
                                differentiable_query_loss(model, initial, task, sup_eps), initial
                            )
                            for resample in protocol["support_resamples"]:
                                for budget in protocol["budgets"]:
                                    support_seed = resample * 1000 + index
                                    support = support_batch(task, sup_eps, budget, support_seed)
                                    description = support_description(
                                        support,
                                        query,
                                        full_gradient,
                                        query_gradient,
                                        rollout_gradient,
                                        model,
                                    )
                                    for rate in protocol["learning_rates"]:
                                        parameters = initial
                                        for step in range(max(protocol["updates"]) + 1):
                                            if (
                                                time.monotonic() - started
                                                > protocol["timeout_seconds"]
                                            ):
                                                raise TimeoutError(
                                                    "Support-budget diagnostic timeout"
                                                )
                                            if step in protocol["updates"]:
                                                with torch.no_grad():
                                                    support_loss = float(
                                                        prediction_loss(model, parameters, support)
                                                    )
                                                    query_loss = float(
                                                        prediction_loss(model, parameters, query)
                                                    )
                                                    primary = rollout_errors(
                                                        model,
                                                        parameters,
                                                        task,
                                                        sup_eps,
                                                        [1, 10],
                                                        stride=20,
                                                        window_horizon=20,
                                                    )
                                                    long = np.asarray(
                                                        episode_errors(
                                                            model, parameters, task, sup_eps, [100]
                                                        )[100]
                                                    )
                                                    update_norm = float(
                                                        torch.sqrt(
                                                            sum(
                                                                (parameters[k] - p).square().sum()
                                                                for k, p in initial.items()
                                                            )
                                                        )
                                                    )
                                                row = {
                                                    "seed": seed,
                                                    "method": method,
                                                    "split": split,
                                                    "environment": task["id"],
                                                    "support_resample": resample,
                                                    "support_seed": support_seed,
                                                    "budget": budget,
                                                    "learning_rate": rate,
                                                    "step": step,
                                                    "support_delta_mse": support_loss,
                                                    "query_delta_mse": query_loss,
                                                    "h1_nmse": primary[1],
                                                    "h10_nmse": primary[10],
                                                    "h100_nmse": float(long.mean())
                                                    if np.isfinite(long).all()
                                                    else float("inf"),
                                                    "h100_nonfinite_episodes": int(
                                                        np.count_nonzero(~np.isfinite(long))
                                                    ),
                                                    "parameter_update_norm": update_norm,
                                                    **description,
                                                }
                                                if writer is None:
                                                    writer = csv.DictWriter(
                                                        handle, fieldnames=list(row)
                                                    )
                                                    writer.writeheader()
                                                writer.writerow(row)
                                            if step < max(protocol["updates"]):
                                                parameters = adapt(
                                                    model, support, rate, 1, parameters=parameters
                                                )
                            handle.flush()
                            print(
                                f"Budget diagnostic seed={seed} method={method} {split}/{task['id']}",
                                flush=True,
                            )
        record["status"] = "completed"
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
