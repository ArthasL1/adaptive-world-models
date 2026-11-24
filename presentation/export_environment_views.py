"""Render the study's simulator environments for the presentation."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import mujoco
from PIL import Image

from adaptive_world_models.environments import make_environment, reset_episode
from adaptive_world_models.reacher_pilot import make_reacher

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figures"
WIDTH, HEIGHT = 1000, 600


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(env, name, parameters, reset_mode):
    try:
        if reset_mode == "stratified":
            reset_episode(env, {"reset_mode": reset_mode}, episode=0, seed=0)
        else:
            env.reset()
        env.physics.model.vis.global_.offwidth = WIDTH
        env.physics.model.vis.global_.offheight = HEIGHT
        state = {
            "qpos": env.physics.data.qpos.tolist(),
            "qvel": env.physics.data.qvel.tolist(),
        }
        frame = env.physics.render(height=HEIGHT, width=WIDTH, camera_id=0)
        path = OUT / f"{name}_environment.png"
        Image.fromarray(frame).save(path)
        return {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": digest(path),
            "parameters": parameters,
            "reset": {"mode": reset_mode, "seed": 0, "episode": 0},
            "state": state,
            "camera_id": 0,
            "dimensions": [WIDTH, HEIGHT],
        }
    finally:
        env.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cartpole = {"actuator_scale": 1.0, "damping_addition": 0.05}
    reacher = {"shoulder_scale": 1.0, "wrist_scale": 1.0}
    records = [
        capture(make_environment("cartpole", "swingup", cartpole, 0), "cartpole", cartpole, "stratified"),
        capture(make_reacher(reacher, 0), "reacher", reacher, "official"),
    ]
    manifest = {
        "purpose": "Illustrative views of the study environments; not an adaptation result or a new quantitative experiment.",
        "rendering": "Direct dm_control/MuJoCo RGB output; no image compositing or retouching.",
        "model_inputs": "Observed states and actions, not rendered pixels.",
        "versions": {"dm_control": importlib.metadata.version("dm-control"), "mujoco": mujoco.__version__},
        "sources": {
            p: digest(ROOT / p)
            for p in ["src/adaptive_world_models/environments.py", "src/adaptive_world_models/reacher_pilot.py"]
        },
        "images": records,
        "benchmark_reference": "https://arxiv.org/abs/1801.00690",
    }
    (ROOT / "presentation/environment_view_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"images": [r["path"] for r in records]}))


if __name__ == "__main__":
    main()
