"""Support-only adaptation and explicitly privileged simulator identification."""

from collections import OrderedDict

import numpy as np
import torch
from scipy.optimize import least_squares

from .environments import make_environment


@torch.no_grad()
def ridge_head(model, batch, penalty):
    """Fit a regularized residual output head without changing source weights."""
    if penalty <= 0:
        raise ValueError("Ridge penalty must be positive")
    states, actions, targets = batch
    inputs = torch.cat(((states - model.state_mean) / model.state_std, actions), -1)
    features = model.network[:-1](inputs).double()
    features = torch.cat((features, torch.ones_like(features[:, :1])), -1)
    residual = ((targets - model(states, actions)) / model.delta_std).double()
    gram = features.T @ features / len(states)
    rhs = features.T @ residual / len(states)
    correction = torch.linalg.solve(gram + penalty * torch.eye(len(gram)), rhs).float()
    parameters = OrderedDict((k, v.detach().clone()) for k, v in model.named_parameters())
    parameters["network.4.weight"] += correction[:-1].T
    parameters["network.4.bias"] += correction[-1]
    return parameters


def pool_task(new_support, original_query, pool):
    """Use four newly collected episodes and eight fixed, disjoint query episodes."""
    return {
        "id": original_query["id"],
        "states": torch.cat(
            (new_support["states"][4 * pool : 4 * pool + 4], original_query["states"][4:])
        ),
        "actions": torch.cat(
            (new_support["actions"][4 * pool : 4 * pool + 4], original_query["actions"][4:])
        ),
    }


class PhysicsPredictor:
    """Privileged known-structure model; never a compute-matched learned baseline."""

    def __init__(self):
        self.env = make_environment(
            "cartpole", "swingup", {"actuator_scale": 1.0, "damping_addition": 0.0}, 17
        )
        self.env.reset()
        self.physics = self.env.physics
        self.gear = self.physics.model.actuator_gear.copy()
        self.damping = self.physics.model.dof_damping.copy()
        self.substeps = round(self.env.control_timestep() / self.physics.timestep())

    def close(self):
        self.env.close()

    def parameters(self, theta):
        self.physics.model.actuator_gear[:] = self.gear * theta[0]
        self.physics.model.dof_damping[:] = self.damping + theta[1]

    def reset(self, state):
        with self.physics.reset_context():
            self.physics.data.qpos[:] = [state[0], np.arctan2(state[2], state[1])]
            self.physics.data.qvel[:] = state[3:]

    def step(self, action):
        self.env.task.before_step(action, self.physics)
        self.physics.step(self.substeps)
        self.env.task.after_step(self.physics)
        return np.concatenate(
            [np.asarray(v).ravel() for v in self.env.task.get_observation(self.physics).values()]
        )

    def predict(self, states, actions, theta):
        self.parameters(theta)
        results = []
        for state, action in zip(states, actions, strict=True):
            self.reset(state)
            results.append(self.step(action))
        return np.asarray(results)

    def rollout(self, states, actions, theta, horizons):
        self.parameters(theta)
        errors = {h: [] for h in horizons}
        for trajectory, controls in zip(states, actions, strict=True):
            self.reset(trajectory[0])
            for step in range(1, max(horizons) + 1):
                predicted = self.step(controls[step - 1])
                if step in horizons:
                    errors[step].append(predicted - trajectory[step])
        return {h: np.asarray(v) for h, v in errors.items()}


def identify(predictor, batch, delta_std, max_evaluations=12):
    """Estimate only two unknown parameters from support transitions, without labels."""
    states, actions, targets = (np.asarray(v, dtype=np.float64) for v in batch)
    scale = np.asarray(delta_std, dtype=np.float64)
    calls = 0

    def residual(theta):
        nonlocal calls
        calls += 1
        return ((predictor.predict(states, actions, theta) - targets) / scale).ravel()

    result = least_squares(
        residual,
        [1.0, 0.05],
        bounds=([0.2, 0.0], [2.2, 0.6]),
        x_scale=[0.8, 0.2],
        diff_step=1e-3,
        max_nfev=max_evaluations,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    singular = np.linalg.svd(result.jac * np.array([0.8, 0.2]), compute_uv=False)
    return result.x, {
        "optimizer_success": bool(result.success),
        "optimizer_status": int(result.status),
        "function_calls": calls,
        "support_delta_mse": float(np.mean(result.fun**2)),
        "scaled_jacobian_min_singular": float(singular[-1] / np.sqrt(len(result.fun))),
        "scaled_jacobian_condition": float(singular[0] / max(singular[-1], 1e-30)),
    }


def coverage_distance(model, support, query):
    """Distance to the closest support input, normalized using source statistics."""

    def inputs(batch):
        return torch.cat(((batch[0] - model.state_mean) / model.state_std, batch[1]), -1)

    distance = torch.cdist(inputs(query), inputs(support)).min(1).values
    return {
        "query_support_distance_mean": float(distance.mean()),
        "query_support_distance_p95": float(torch.quantile(distance, 0.95)),
    }
