"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def reward(observation, action, next_observation, info):
    # Primary signal: forward velocity of the torso.
    x_vel = float(info.get('x_velocity', 0.0))

    # Control cost: discourage saturated / jerky actions.
    ctrl_cost = 0.001 * float(np.sum(np.square(action)))

    # Posture/stability bonus: hopper observation[0] is torso height,
    # observation[1] is torso angle. Reward staying upright and tall,
    # which keeps episodes alive long enough to accumulate forward progress.
    height = float(next_observation[0]) if len(next_observation) > 0 else 0.0
    angle = float(next_observation[1]) if len(next_observation) > 1 else 0.0
    alive_bonus = 0.5 * float(np.clip(height - 0.7, 0.0, 0.5))
    upright_bonus = 0.2 * float(np.cos(np.clip(angle, -1.0, 1.0)))

    # Penalize large angular deviation to avoid leaning/falling forward.
    angle_penalty = 0.05 * float(np.square(angle))

    return x_vel - ctrl_cost + alive_bonus + upright_bonus - angle_penalty
# EVOLVE-BLOCK-END
