"""Official dm_control environments with documented physical parameter changes."""

import numpy as np
from dm_control import suite


def make_environment(domain: str, task: str, specification: dict, seed: int):
    env = suite.load(domain, task, task_kwargs={"random": seed})
    physics = env.physics
    original_gear = physics.model.actuator_gear.copy()
    original_damping = physics.model.dof_damping.copy()
    physics.model.actuator_gear[:] = original_gear * specification["actuator_scale"]
    # Cartpole's native damping is tiny. An additive intervention has a meaningful scale.
    physics.model.dof_damping[:] = original_damping + specification["damping_addition"]
    physics.forward()
    return env


def observation_vector(time_step) -> np.ndarray:
    return np.concatenate(
        [np.asarray(value).reshape(-1) for value in time_step.observation.values()]
    ).astype(np.float32)
