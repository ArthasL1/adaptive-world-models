"""Write unseen stratified task specifications without loading any model outcomes."""

import json
from pathlib import Path

import numpy as np

from adaptive_world_models.reacher_revalidation import audit_new_pairs


def main():
    rng = np.random.default_rng(20261201)
    tasks = []
    for group in ("single", "composition", "ood"):
        for index in range(8):
            pair = rng.uniform(0.6, 1.4, size=2)
            if group == "single":
                pair[1 - index % 2] = 1
            elif group == "ood":
                # Four single-axis shifts, then four combinations with both axes outside.
                if index < 4:
                    axis = index // 2
                    pair[axis] = rng.uniform(*((0.4, 0.6) if index % 2 == 0 else (1.4, 1.65)))
                else:
                    pair[0] = rng.uniform(*((0.4, 0.6) if index % 2 == 0 else (1.4, 1.65)))
                    pair[1] = rng.uniform(*((1.4, 1.65) if index % 2 == 0 else (0.4, 0.6)))
            tasks.append(
                {
                    "id": f"rsg_test_{group}_{index}",
                    "group": group,
                    "shoulder_scale": round(float(pair[0]), 6),
                    "wrist_scale": round(float(pair[1]), 6),
                }
            )
    audit_new_pairs(tasks)
    config = {
        "experiment": "reacher_structured_v1",
        "task_generation_seed": 20261201,
        "task_generation": "8 single-axis in-range, 8 compositional in-range, 8 out-of-range (4 single-axis and 4 opposing two-axis shifts); uniform draws within declared strata",
        "seeds": [0, 1, 2],
        "budgets": [20, 100],
        "timeout_seconds": 1800,
        "test_collection_seeds": [1110120101, 1120120101, 1130120101],
        "test_support_seed": 1150120101,
        "test_tasks": tasks,
        "primary": {
            "group": "ood",
            "budget": 20,
            "adaptation": "selected",
            "metrics": ["h100_nmse", "h100_p95"],
        },
        "data": {
            "episodes_per_environment": 12,
            "support_episodes": 4,
            "steps": 100,
            "action_hold": 5,
            "reset_mode": "official",
        },
        "interpretation": "All methods and variants evaluated once on fresh paired tasks. No further tuning after final-test observations.",
    }
    path = Path("configs/reacher_structure_test.json")
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(config, indent=2) + "\n")
    print(f"Specified {len(tasks)} unseen tasks at {path}")


if __name__ == "__main__":
    main()
