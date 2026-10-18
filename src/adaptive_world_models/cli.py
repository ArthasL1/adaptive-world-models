"""Command-line entry points for reproducible data collection and pilot experiments."""

import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from .config import config_hash, dataset_hash, load_config
from .data import collect, file_hash, load_dataset
from .evaluation import evaluate
from .plotting import plot_results
from .stability import evaluate_stability
from .training import load_models, train


def provenance(config: dict, manifest: dict, device: torch.device) -> dict:
    def git(*arguments):
        result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)
        return result.stdout.strip()

    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_hash": config_hash(config),
        "data_manifest": manifest,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "dm-control", "mujoco", "matplotlib")
        },
        "interpretation": "Pipeline pilot only; not evidence of superiority or novelty.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("collect", "run", "evaluate"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", type=Path, required=True)
        subparser.add_argument("--data", type=Path, required=True)
        if command in ("run", "evaluate"):
            subparser.add_argument("--output", type=Path, required=True)
            subparser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if command == "evaluate":
            subparser.add_argument("--checkpoints", type=Path, required=True)
    plot_parser = subparsers.add_parser("plot")
    plot_parser.add_argument("--results", type=Path, required=True)
    plot_parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "plot":
        print(plot_results(arguments.results, arguments.output))
        return
    config = load_config(arguments.config)
    if arguments.command == "collect":
        collect(config, arguments.data)
        return
    if arguments.output.exists():
        raise FileExistsError(f"Refusing to overwrite run: {arguments.output}")
    arguments.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(arguments.device)
    dataset, manifest = load_dataset(arguments.data, config, device)
    metadata = provenance(config, manifest, device)
    if arguments.command == "evaluate":
        source_path = arguments.checkpoints / "provenance.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source.get("status") != "completed":
            raise ValueError("Checkpoint source run did not complete")
        if any(source["config"][key] != config[key] for key in ("training", "model")):
            raise ValueError("Training/model configuration differs from checkpoint source")
        if source["config"].get("checkpoint_selection") != config.get("checkpoint_selection"):
            raise ValueError("Checkpoint selection differs from checkpoint source")
        if dataset_hash(source["config"]) != dataset_hash(config):
            raise ValueError("Checkpoint source used different collection settings")
        if source["data_manifest"]["files"] != manifest["files"]:
            raise ValueError("Checkpoint source used different data")
        metadata["checkpoint_source"] = {
            "path": str(arguments.checkpoints),
            "provenance_sha256": file_hash(source_path),
            "git_commit": source["git_commit"],
            "files": {
                str(path.relative_to(arguments.checkpoints)): file_hash(path)
                for path in arguments.checkpoints.glob("seed_*/*.pt")
            },
        }
    metadata_path = arguments.output / "provenance.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    all_rows, selected_settings = [], {}
    stability_rows, stability_details = [], []
    started = time.monotonic()
    try:
        for seed in config["training"]["seeds"]:
            if arguments.command == "evaluate":
                models = load_models(arguments.checkpoints / f"seed_{seed}", config, device)
            else:
                models = train(dataset, config, seed, arguments.output / f"seed_{seed}", device)
            rows, settings = evaluate(models, dataset, config, seed)
            all_rows.extend(rows)
            selected_settings[str(seed)] = settings
            if "stability" in config:
                rows, details = evaluate_stability(models, dataset, config, seed, settings)
                stability_rows.extend(rows)
                stability_details.extend(details)
        csv_path = arguments.output / "metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        (arguments.output / "adaptation_selection.json").write_text(
            json.dumps(selected_settings, indent=2), encoding="utf-8"
        )
        plot_results(csv_path, arguments.output)
        if stability_rows:
            with (arguments.output / "stability.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(stability_rows[0]))
                writer.writeheader()
                writer.writerows(stability_rows)
            (arguments.output / "stability_details.json").write_text(
                json.dumps(stability_details, indent=2), encoding="utf-8"
            )
        metadata["status"] = "completed"
        print(f"Completed pilot: {csv_path}", flush=True)
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error_type"] = type(error).__name__
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
