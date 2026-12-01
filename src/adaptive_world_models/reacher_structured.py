"""Bounded angular-increment Reacher experiment; original pipelines remain immutable."""

import argparse
import copy
import hashlib
import json
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .adaptation import adapt, prediction_loss
from .cli import provenance
from .data import file_hash, fit_normalization, sample_batch, transitions
from .evaluation import checkpoint_score
from .reacher_budget import evaluate, load_tasks, summarize_arms, training_config
from .reacher_geometry import historical_inputs, project_angles
from .reacher_revalidation import choose, tree_hashes, write_gzip
from .replication import write_csv
from .revalidation import code_hashes, save_json
from .training import state_hash


def angular_increments(states, targets):
    before = states[..., :4].reshape(*states.shape[:-1], 2, 2)
    after = targets[..., :4].reshape(*targets.shape[:-1], 2, 2)
    cross = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    dot = (before * after).sum(-1)
    return torch.cat((torch.atan2(cross, dot), targets[..., 4:] - states[..., 4:]), -1)


def structured_normalization(source):
    """Fit both the unchanged physical loss scale and decoder scale on source only."""
    increments = []
    for task in source:
        states, _, targets = transitions(task, 0, len(task["states"]))
        increments.append(angular_increments(states, targets))
    increments = torch.cat(increments)
    return {
        **fit_normalization(source),
        "increment_mean": increments.mean(0),
        "increment_std": increments.std(0, unbiased=False).clamp_min(1e-3),
    }


class AngularDynamicsModel(nn.Module):
    """Two angle increments and two velocity increments decoded to six physical states."""

    def __init__(self, width, normalization):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 4)
        )
        for name, value in normalization.items():
            self.register_buffer(name, value.detach().clone())

    def forward(self, states, actions):
        inputs = torch.cat(((states - self.state_mean) / self.state_std, actions), -1)
        delta = self.network(inputs) * self.increment_std + self.increment_mean
        pairs = project_angles(states)[..., :4].reshape(*states.shape[:-1], 2, 2)
        cosine, sine = delta[..., :2].cos(), delta[..., :2].sin()
        rotated = torch.stack(
            (
                pairs[..., 0] * cosine - pairs[..., 1] * sine,
                pairs[..., 1] * cosine + pairs[..., 0] * sine,
            ),
            -1,
        )
        return torch.cat((rotated.flatten(-2), states[..., 4:] + delta[..., 2:]), -1)


def load_structured(directory):
    models = {}
    for method in ("maml", "pretrained", "random_init"):
        record = torch.load(directory / f"{method}.pt", weights_only=True)
        state = record["state_dict"]
        norm = {k: v for k, v in state.items() if not k.startswith("network.")}
        model = AngularDynamicsModel(state["network.0.weight"].shape[0], norm)
        model.load_state_dict(state)
        models[method] = model
    return models


def train_structured(dataset, config, seed, output, smoke=False):
    """Match the historical RNG streams, objectives, budgets and checkpoint policy."""
    torch.manual_seed(seed)
    initial = AngularDynamicsModel(
        config["model"]["width"], structured_normalization(dataset["train"])
    )
    models = {m: copy.deepcopy(initial) for m in ("pretrained", "maml", "random_init")}
    tasks, settings = dataset["train"], config["training"]
    n = config["data"]["support_episodes"]
    support = [transitions(t, 0, n) for t in tasks]
    query = [transitions(t, n, len(t["states"])) for t in tasks]
    pooled = [transitions(t, 0, len(t["states"])) for t in tasks]
    output.mkdir(parents=True, exist_ok=False)
    metadata = {}
    for method in ("pretrained", "maml"):
        model, rng = models[method], np.random.default_rng(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["outer_lr"])
        best_score, best_state, best_iteration = float("inf"), None, None
        digest, terms = hashlib.sha256(), 0
        started = time.monotonic()
        with (output / f"{method}_training.jsonl").open("w", encoding="utf-8", newline="\n") as log:
            for iteration in range(1, settings["iterations"] + 1):
                if time.monotonic() - started > settings["timeout_seconds"]:
                    raise TimeoutError("Structured training exceeded its fixed deadline")
                optimizer.zero_grad()
                indices = rng.choice(len(tasks), settings["meta_batch_size"], replace=False)
                losses = []
                for index in indices:
                    digest.update(int(index).to_bytes(4, "little"))
                    if method == "maml":
                        batch_support = sample_batch(
                            support[index],
                            settings["support_size"],
                            rng,
                            nested=settings.get("nested_support", False),
                        )
                        batch = sample_batch(query[index], settings["query_size"], rng)
                        for tensor in batch_support:
                            digest.update(tensor.detach().cpu().numpy().tobytes())
                        parameters = adapt(
                            model,
                            batch_support,
                            settings["inner_lr"],
                            settings["inner_steps"],
                            create_graph=True,
                        )
                    else:
                        batch = sample_batch(pooled[index], settings["pooled_batch_size"], rng)
                        parameters = OrderedDict(model.named_parameters())
                    terms += len(batch[0])
                    loss = prediction_loss(model, parameters, batch)
                    for tensor in batch[:2]:
                        digest.update(tensor.detach().cpu().numpy().tobytes())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Nonfinite structured loss: {method}/{seed}/{iteration}"
                        )
                    (loss / len(indices)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if (
                    iteration % settings["validate_every"] == 0
                    or iteration == settings["iterations"]
                ):
                    score = checkpoint_score(model, dataset["validation"], config)
                    if not np.isfinite(score):
                        raise FloatingPointError("Nonfinite structured checkpoint score")
                    log.write(
                        json.dumps(
                            {
                                "iteration": iteration,
                                "loss": float(np.mean(losses)),
                                "validation_post_adaptation_nmse": score,
                            }
                        )
                        + "\n"
                    )
                    log.flush()
                    if score < best_score:
                        best_score, best_state, best_iteration = (
                            score,
                            copy.deepcopy(model.state_dict()),
                            iteration,
                        )
                    if iteration % 300 == 0 or iteration == settings["iterations"]:
                        print(
                            f"structured {method} seed={seed} updates={iteration} score={score:.6f} best={best_iteration}",
                            flush=True,
                        )
        result = {
            "seed": seed,
            "method": method,
            "best_iteration": best_iteration,
            "validation_score": best_score,
            "elapsed_seconds": time.monotonic() - started,
            "final_state_sha256": state_hash(model.state_dict()),
            "selected_state_sha256": state_hash(best_state),
            "sample_stream_sha256": digest.hexdigest(),
            "outer_target_terms": terms,
            "source_transition_draws": settings["iterations"] * settings["meta_batch_size"] * 164,
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_selection": config["checkpoint_selection"],
            "outer_objective": settings["outer_objective"],
        }
        if not smoke:
            historical = json.loads(
                Path(f"outputs/reacher_budget_v1/training/seed_{seed}/metadata.json").read_text()
            )[method]
            for field in ("sample_stream_sha256", "outer_target_terms", "source_transition_draws"):
                assert result[field] == historical[field], (method, field)
            result["historical_sample_stream_verified"] = True
        torch.save({"state_dict": model.state_dict(), **result}, output / f"{method}_final.pt")
        torch.save({"state_dict": best_state, **result}, output / f"{method}.pt")
        model.load_state_dict(best_state)
        metadata[method] = result
    torch.save({"state_dict": initial.state_dict(), "seed": seed}, output / "random_init.pt")
    save_json(output / "metadata.json", metadata)
    return models, metadata


def run(config, smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    geometry_config = json.loads(Path("configs/reacher_geometry.json").read_text())
    _, inputs, _ = historical_inputs(geometry_config)
    assert json.loads(Path("results/reacher_geometry_v1/gate.json").read_text())[
        "proceed_to_structured_training_pilot"
    ]
    protocol = json.loads(Path(config["reference_protocol"]).read_text())
    training = training_config(protocol)
    root = Path("outputs") / (config["experiment"] + ("_smoke" if smoke else ""))
    archive = Path("results") / (config["experiment"] + ("_smoke" if smoke else "")) / "validation"
    output = root / "validation"
    output.mkdir(parents=True, exist_ok=False)
    archive.mkdir(parents=True, exist_ok=False)
    dataset = {
        "train": load_tasks(Path("data/reacher_pilot_v1/source")),
        "validation": load_tasks(Path("data/reacher_pilot_v1/validation_0")),
    }
    datasets = [
        load_tasks(Path(f"data/reacher_revalidation_v1/validation/collection_{c}"))
        for c in range(3)
    ]
    for directory in (
        Path("data/reacher_pilot_v1/source"),
        Path("data/reacher_pilot_v1/validation_0"),
    ):
        inputs.update({(directory / p).as_posix(): h for p, h in tree_hashes(directory).items()})
    if smoke:
        training["training"].update(iterations=2, validate_every=2)
        datasets = [datasets[0][:1]]
        protocol = {**protocol, "learning_rates": [0.01], "update_steps": [1]}
    tracked_dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    ).decode()
    if not smoke and tracked_dirty:
        raise ValueError("Commit tracked experiment changes before full training")
    meta = provenance(config, {}, torch.device("cpu"))
    meta.update(
        smoke=smoke,
        code_hashes=code_hashes(),
        input_hashes=inputs,
        training_config=training,
        tracked_source_clean=not bool(tracked_dirty),
        status="running",
    )
    save_json(archive / "provenance.json", meta)
    save_json(archive / "protocol.json", config)
    started, rows, supports, training_metadata = time.monotonic(), [], [], {}
    deadline = started + config["timeout_seconds"]
    for seed in [0] if smoke else config["seeds"]:
        models, metadata = train_structured(
            dataset, training, seed, root / "training" / f"seed_{seed}", smoke
        )
        training_metadata[str(seed)] = metadata
        current, identities = evaluate(
            models,
            datasets,
            protocol["validation_tasks"],
            protocol,
            seed,
            "structured",
            "validation",
            output,
            deadline,
        )
        rows.extend(current)
        supports.extend(identities)
    cells, seeds, summary = summarize_arms(rows)
    choices, scores = choose(cells, protocol)
    write_gzip(archive / "metrics.csv.gz", rows)
    for name, records in (
        ("support_samples", supports),
        ("seed_collection_summary", cells),
        ("seed_summary", seeds),
        ("summary", summary),
        ("candidate_scores", scores),
    ):
        write_csv(archive / f"{name}.csv", records)
    save_json(archive / "training_metadata.json", training_metadata)
    for path in (root / "training").glob("seed_*/*_training.jsonl"):
        (archive / f"{path.parent.name}_{path.name}").write_bytes(path.read_bytes())
    assert all(file_hash(Path(p)) == h for p, h in inputs.items())
    assert code_hashes() == meta["code_hashes"]
    meta.update(
        status="completed",
        elapsed_seconds=time.monotonic() - started,
        output_hashes=tree_hashes(root),
        report_and_slides_unchanged=True,
        interpretation="Validation-only structured dynamics experiment; no final test observations.",
    )
    save_json(archive / "provenance.json", meta)
    save_json(
        archive / "selection_seal.json",
        {
            "choices": choices,
            "config": config,
            "code_hashes": meta["code_hashes"],
            "input_hashes": inputs,
            "checkpoint_hashes": tree_hashes(root / "training"),
            "archive_hashes": tree_hashes(archive),
            "source_commit": meta["git_commit"],
        },
    )
    print(
        json.dumps({"status": "completed", "choices": choices, "seconds": meta["elapsed_seconds"]}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/reacher_structured.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.smoke)


if __name__ == "__main__":
    main()
