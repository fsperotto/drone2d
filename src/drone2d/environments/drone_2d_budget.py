import numpy as np

from drone2d.environments.drone_2d import Drone2dEnv
from drone2d.environments.utils import distance_normalized


class Drone2dBudgetEnv(Drone2dEnv):
    """Reward approaching the recharger when the battery is low."""

    scene_defaults = (True, True, False)

    def _calculate_reward(self, obs, reached_target, picked_up, delivered) -> float:
        if obs[14]:
            distance = distance_normalized(*obs[4:6], *obs[8:10])
            return float(np.exp(-self.reward_distance_beta * distance))
        if not self.target_enabled:
            return 0.0
        distance = distance_normalized(*obs[4:6], *obs[6:8])
        return float(np.exp(-self.reward_distance_beta * distance)) + (
            self.reward_goal if reached_target else 0.0
        )
