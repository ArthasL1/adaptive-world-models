"""Matched-architecture pooled training and full second-order MAML."""

import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .adaptation import adapt, prediction_loss, sequence_loss
from .data import fit_normalization, sample_batch, sequence_pool, transitions
from .evaluation import checkpoint_score
from .models import DynamicsModel


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(dataset: dict, config: dict, seed: int, output: Path, device: torch.device) -> dict:
    torch.manual_seed(seed)
    normalization = fit_normalization(dataset["train"])
    example = dataset["train"][0]
    initial = DynamicsModel(
        example["states"].shape[-1],
        example["actions"].shape[-1],
        config["model"]["width"],
        normalization,
    ).to(device)
    models = {method: copy.deepcopy(initial) for method in ("pretrained", "maml", "random_init")}
    settings = config["training"]
    support_episodes = config["data"]["support_episodes"]
    train_tasks = dataset["train"]
    support_pools = [transitions(task, 0, support_episodes) for task in train_tasks]
    objective = settings.get("outer_objective", {"mode": "single_step", "horizon": 1})
    mode, horizon = objective["mode"], objective["horizon"]

    def outer_pool(task, start):
        if mode == "single_step":
            return transitions(task, start, len(task["states"]))
        return sequence_pool(task, start, len(task["states"]), horizon)

    query_pools = [outer_pool(task, support_episodes) for task in train_tasks]
    all_pools = [outer_pool(task, 0) for task in train_tasks]
    output.mkdir(parents=True, exist_ok=True)
    for method in ("pretrained", "maml"):
        model = models[method]
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
        best_score, best_state, best_iteration = float("inf"), None, None
        started = time.monotonic()
        sample_digest, outer_target_terms = hashlib.sha256(), 0
        log_path = output / f"{method}_training.jsonl"
        with log_path.open("w", encoding="utf-8") as log:
            for iteration in range(1, settings["iterations"] + 1):
                if time.monotonic() - started > settings["timeout_seconds"]:
                    raise TimeoutError(f"{method} exceeded its configured training timeout")
                optimizer.zero_grad()
                losses = []
                indices = rng.choice(len(train_tasks), settings["meta_batch_size"], replace=False)
                for index in indices:
                    sample_digest.update(int(index).to_bytes(4, "little"))
                    if method == "maml":
                        support = sample_batch(
                            support_pools[index],
                            settings["support_size"],
                            rng,
                            nested=settings.get("nested_support", False),
                        )
                        query = sample_batch(query_pools[index], settings["query_size"], rng)
                        for tensor in support:
                            sample_digest.update(tensor.detach().cpu().numpy().tobytes())
                        parameters = adapt(
                            model,
                            support,
                            settings["inner_lr"],
                            settings["inner_steps"],
                            create_graph=True,
                        )
                        batch = query
                    else:
                        batch = sample_batch(
                            all_pools[index],
                            settings.get(
                                "pooled_batch_size",
                                settings["support_size"] + settings["query_size"],
                            ),
                            rng,
                        )
                        parameters = OrderedDict(model.named_parameters())
                    if mode == "single_step":
                        anchors = batch[:2]
                        outer_target_terms += len(batch[0])
                        loss = prediction_loss(model, parameters, batch)
                    else:
                        anchors = (batch[0][:, 0], batch[1][:, 0])
                        outer_target_terms += int(batch[2].sum())
                        loss = sequence_loss(model, parameters, batch, mode)
                    for tensor in anchors:
                        sample_digest.update(tensor.detach().cpu().numpy().tobytes())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {method} loss")
                    (loss / len(indices)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if (
                    iteration % settings["validate_every"] == 0
                    or iteration == settings["iterations"]
                ):
                    score = checkpoint_score(model, dataset["validation"], config)
                    record = {
                        "iteration": iteration,
                        "loss": float(np.mean(losses)),
                        "validation_post_adaptation_nmse": score,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(
                        f"{method} seed={seed} step={iteration} validation={score:.6f}", flush=True
                    )
                    if score < best_score:
                        best_score, best_state, best_iteration = (
                            score,
                            copy.deepcopy(model.state_dict()),
                            iteration,
                        )
        if best_state is None:
            raise FloatingPointError(f"No valid {method} checkpoint")
        final_state_hash = state_hash(model.state_dict())
        model.load_state_dict(best_state)
        torch.save(
            {
                "state_dict": best_state,
                "seed": seed,
                "method": method,
                "best_iteration": best_iteration,
                "validation_score": best_score,
                "elapsed_seconds": time.monotonic() - started,
                "final_state_sha256": final_state_hash,
                "selected_state_sha256": state_hash(best_state),
                "checkpoint_selection": config.get("checkpoint_selection", {"mode": "legacy"}),
                "outer_objective": objective,
                "sample_stream_sha256": sample_digest.hexdigest(),
                "outer_target_terms": outer_target_terms,
                "source_transition_draws": settings["iterations"]
                * settings["meta_batch_size"]
                * (
                    settings["support_size"] + settings["query_size"]
                    if method == "maml"
                    else settings.get(
                        "pooled_batch_size", settings["support_size"] + settings["query_size"]
                    )
                ),
            },
            output / f"{method}.pt",
        )
    torch.save(
        {"state_dict": models["random_init"].state_dict(), "seed": seed}, output / "random_init.pt"
    )
    return models


def load_models(directory: Path, config: dict, device: torch.device) -> dict:
    """Load a completed run for validation-only retuning without retraining."""
    models = {}
    for method in ("pretrained", "maml", "random_init"):
        checkpoint = torch.load(directory / f"{method}.pt", map_location=device, weights_only=True)
        state = checkpoint["state_dict"]
        normalization = {
            key: state[key] for key in ("state_mean", "state_std", "delta_mean", "delta_std")
        }
        state_dim = len(state["state_mean"])
        action_dim = state["network.0.weight"].shape[1] - state_dim
        model = DynamicsModel(state_dim, action_dim, config["model"]["width"], normalization).to(
            device
        )
        model.load_state_dict(state)
        models[method] = model
    return models
