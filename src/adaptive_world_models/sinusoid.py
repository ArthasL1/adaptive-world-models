"""Sine regression using the same exact-MAML inner loop as the dynamics project."""

import argparse
import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .data import file_hash
from .training import state_hash


class SineRegressor(nn.Module):
    """A 1-40-40-1 ReLU network supporting shared or independent task weights."""

    def __init__(self, width=40):
        super().__init__()
        for index, (left, right) in enumerate(((1, width), (width, width), (width, 1)), 1):
            weight = nn.Parameter(torch.empty(left, right))
            nn.init.trunc_normal_(weight, std=0.01, a=-0.02, b=0.02)
            self.register_parameter(f"w{index}", weight)
            self.register_parameter(f"b{index}", nn.Parameter(torch.zeros(right)))
        self.register_buffer("delta_std", torch.ones(1))

    def forward(self, states, actions):
        hidden = torch.relu(states @ self.w1 + self.b1)
        hidden = torch.relu(hidden @ self.w2 + self.b2)
        return hidden @ self.w3 + self.b3


def task_parameters(model, count):
    """Expand a shared initialization without breaking the meta-gradient link."""
    return OrderedDict(
        (
            name,
            value.reshape((1, 1, -1) if name.startswith("b") else (1, *value.shape)).expand(
                (count, 1, value.numel()) if name.startswith("b") else (count, *value.shape)
            ),
        )
        for name, value in model.named_parameters()
    )


def adapt_tasks(model, batch, learning_rate, steps, create_graph=False, parameters=None):
    """Use the existing adapt() loop for independent tasks in one tensor batch.

    prediction_loss averages across tasks. Multiplying alpha by task count
    cancels this reduction for independent fast weights, so each task receives
    exactly alpha times its own mean-loss gradient. Tests compare against loops.
    """
    count = len(batch[0])
    if parameters is None:
        parameters = task_parameters(model, count)
    return adapt(model, batch, learning_rate * count, steps, create_graph, parameters)


def batch(x, y):
    return x, x.new_empty((*x.shape[:-1], 0)), y


def draw_tasks(
    rng,
    count,
    samples,
    amplitude=(0.1, 5.0),
    phase=(0.0, np.pi),
    input_range=(-5.0, 5.0),
    forbidden=None,
):
    """Draw fresh task identities and independent inputs; reject reserved identities."""
    identities = rng.uniform(
        np.array([amplitude[0], phase[0]]), np.array([amplitude[1], phase[1]]), size=(count, 2)
    )
    if forbidden:
        for index in range(count):
            while tuple(identities[index]) in forbidden:
                identities[index] = rng.uniform([amplitude[0], phase[0]], [amplitude[1], phase[1]])
    x = rng.uniform(*input_range, size=(count, samples, 1))
    y = identities[:, 0, None, None] * np.sin(x - identities[:, 1, None, None])
    return identities, torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def make_evaluation(config, destination):
    """Reserve disjoint task identities and nested supports before training."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    metadata, forbidden = {}, set()
    for split in ("validation", "test"):
        settings = config["evaluation"]
        rng = np.random.default_rng(settings[f"{split}_seed"])
        count = settings[f"{split}_tasks"]
        support_size, query_size = max(settings["budgets"]), settings["query_size"]
        identities, x, y = draw_tasks(
            rng,
            count,
            support_size + query_size,
            amplitude=config["task"]["amplitude"],
            phase=config["task"]["phase"],
            input_range=config["task"]["input_range"],
            forbidden=forbidden,
        )
        assert len(set(map(tuple, identities))) == count
        forbidden.update(map(tuple, identities))
        path = destination / f"{split}.npz"
        np.savez_compressed(
            path,
            identities=identities,
            support_x=x[:, :support_size].numpy(),
            support_y=y[:, :support_size].numpy(),
            query_x=x[:, support_size:].numpy(),
            query_y=y[:, support_size:].numpy(),
        )
        metadata[split] = {
            "sha256": file_hash(path),
            "tasks": count,
            "seed": settings[f"{split}_seed"],
            "path": path.name,
        }
    return metadata, forbidden


def load_evaluation(directory, split):
    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        return {key: torch.tensor(archive[key]) for key in archive.files}


def adaptation_curve(model, tasks, budget, learning_rate, steps):
    """Per-task held-out MSE at every update, keeping the support set fixed."""
    support = batch(tasks["support_x"][:, :budget], tasks["support_y"][:, :budget])
    parameters = task_parameters(model, len(support[0]))
    records = []
    for step in range(steps + 1):
        with torch.no_grad():
            prediction = functional_call(
                model, parameters, (tasks["query_x"], tasks["query_x"][..., :0])
            )
            errors = (prediction - tasks["query_y"]).square().mean((1, 2))
            errors = torch.where(
                torch.isfinite(errors), errors, torch.full_like(errors, float("inf"))
            )
            records.append(errors.cpu().numpy())
        if step < steps:
            parameters = adapt_tasks(model, support, learning_rate, 1, parameters=parameters)
    return np.stack(records, axis=1)


def train_models(config, seed, output, reserved, validation):
    torch.manual_seed(seed)
    initial = SineRegressor(config["model"]["width"])
    settings = config["training"]
    models = {
        name: copy.deepcopy(initial)
        for name in ("maml", "pretrained", "pretrained_support", "random_init")
    }
    metadata = {}
    for method in ("pretrained_support", "pretrained", "maml"):
        model = models[method]
        rng = np.random.default_rng(seed + settings["data_seed_offset"])
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"], eps=1e-8)
        digest = hashlib.sha256()
        started = time.monotonic()
        with (output / f"{method}_training.jsonl").open("w", encoding="utf-8", newline="\n") as log:
            for iteration in range(1, settings["iterations"] + 1):
                if time.monotonic() - started > settings["timeout_seconds"]:
                    raise TimeoutError(f"{method} seed {seed} exceeded training timeout")
                identities, x, y = draw_tasks(
                    rng,
                    settings["meta_batch_size"],
                    settings["support_size"] + settings["query_size"],
                    amplitude=config["task"]["amplitude"],
                    phase=config["task"]["phase"],
                    input_range=config["task"]["input_range"],
                    forbidden=reserved,
                )
                for value in (identities, x.numpy(), y.numpy()):
                    digest.update(value.tobytes())
                cut = settings["support_size"]
                support = batch(x[:, :cut], y[:, :cut])
                query = batch(x[:, cut:], y[:, cut:])
                optimizer.zero_grad()
                if method == "maml":
                    parameters = adapt_tasks(
                        model,
                        support,
                        settings["inner_lr"],
                        settings["inner_steps"],
                        create_graph=True,
                    )
                    loss = prediction_loss(model, parameters, query)
                else:
                    loss = prediction_loss(
                        model,
                        dict(model.named_parameters()),
                        support if method == "pretrained_support" else batch(x, y),
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss: {method}")
                loss.backward()
                if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError(f"Nonfinite gradient: {method}")
                optimizer.step()
                if iteration % settings["log_every"] == 0 or iteration == settings["iterations"]:
                    score = float(
                        adaptation_curve(model, validation, 10, settings["inner_lr"], 1)[
                            :, 1
                        ].mean()
                    )
                    record = {
                        "iteration": iteration,
                        "loss": float(loss.detach()),
                        "validation_k10_step1_mse": score,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(
                        f"{method} seed={seed} iteration={iteration} validation={score:.6f}",
                        flush=True,
                    )
        metadata[method] = {
            "seed": seed,
            "method": method,
            "iteration": settings["iterations"],
            "checkpoint_rule": "fixed_final_iteration",
            "elapsed_seconds": time.monotonic() - started,
            "state_sha256": state_hash(model.state_dict()),
            "sample_stream_sha256": digest.hexdigest(),
            "source_tasks": settings["iterations"] * settings["meta_batch_size"],
            "source_label_uses": settings["iterations"]
            * settings["meta_batch_size"]
            * (
                settings["support_size"]
                if method == "pretrained_support"
                else settings["support_size"] + settings["query_size"]
            ),
        }
    for method, model in models.items():
        torch.save(
            {"state_dict": model.state_dict(), **metadata.get(method, {"seed": seed})},
            output / f"{method}.pt",
        )
    assert len({r["sample_stream_sha256"] for r in metadata.values()}) == 1
    return models, metadata


def evaluate_models(models, config, validation, test, seed, output):
    """Retain the paper-rate curves plus validation-tuned rates for every method."""
    settings = config["evaluation"]
    selections, validation_rows, curves = {}, [], {}
    for name, model in models.items():
        selections[name] = {}
        for budget in settings["budgets"]:
            candidates = []
            for rate in settings["learning_rates"]:
                curve = adaptation_curve(model, validation, budget, rate, max(settings["steps"]))
                score = float(curve[:, settings["rate_selection_step"]].mean())
                candidates.append((score, rate))
                for step in settings["steps"]:
                    validation_rows.append(
                        {
                            "seed": seed,
                            "method": name,
                            "budget": budget,
                            "learning_rate": rate,
                            "step": step,
                            "mse": float(curve[:, step].mean()),
                            "nonfinite_tasks": int(np.count_nonzero(~np.isfinite(curve[:, step]))),
                        }
                    )
            score, rate = min(candidates)
            if not np.isfinite(score):
                raise FloatingPointError(f"No finite validation choice for {name}, K={budget}")
            selections[name][str(budget)] = {
                "learning_rate": rate,
                "validation_mse": score,
                "selection_step": settings["rate_selection_step"],
            }
            for protocol, selected_rate in (
                ("paper_rate", config["training"]["inner_lr"]),
                ("validation_rate", rate),
            ):
                curves[f"{name}__{budget}__{protocol}"] = adaptation_curve(
                    model, test, budget, selected_rate, max(settings["steps"])
                )
    np.savez_compressed(output / "test_curves.npz", **curves)
    for name, content in (
        ("adaptation_selection.json", selections),
        ("validation_metrics.json", validation_rows),
    ):
        (output / name).write_text(json.dumps(content, indent=2), encoding="utf-8", newline="\n")
    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke:
        config["training"].update(iterations=100, log_every=100)
        config["training"]["seeds"] = [0]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, reserved = make_evaluation(config, args.output / "data")
    record = provenance(config, manifest, torch.device("cpu"))
    record["interpretation"] = (
        "Paper-informed sine regression reproduction; not a bitwise TensorFlow reproduction."
    )
    record["smoke_source_validation_only"] = args.smoke
    path = args.output / "provenance.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    started = time.monotonic()
    try:
        validation = load_evaluation(args.output / "data", "validation")
        all_metadata = {}
        for seed in config["training"]["seeds"]:
            destination = args.output / f"seed_{seed}"
            destination.mkdir()
            models, metadata = train_models(config, seed, destination, reserved, validation)
            all_metadata[str(seed)] = metadata
            if not args.smoke:
                test = load_evaluation(args.output / "data", "test")
                evaluate_models(models, config, validation, test, seed, destination)
        (args.output / "training_metadata.json").write_text(
            json.dumps(all_metadata, indent=2), encoding="utf-8", newline="\n"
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
