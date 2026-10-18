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


def reset_episode(env, data_config: dict, episode: int, seed: int):
    """Optional custom initial-state distribution, followed by physical trajectories."""
    time_step = env.reset()
    if data_config.get("reset_mode", "official") == "official":
        return time_step
    # Each disjoint partition cycles through four strata, independently jittered.
    # A separate stream leaves action draws unchanged by reset-policy details.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 271828]))
    centers = np.array([0.0, np.pi / 2, np.pi, -np.pi / 2])
    angle = centers[episode % 4] + rng.uniform(-np.pi / 12, np.pi / 12)
    with env.physics.reset_context():
        env.physics.data.qpos[:] = [rng.uniform(-0.5, 0.5), angle]
        env.physics.data.qvel[:] = [rng.uniform(-0.5, 0.5), rng.uniform(-1.0, 1.0)]
    return time_step._replace(observation=env.task.get_observation(env.physics))
