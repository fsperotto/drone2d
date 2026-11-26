import numpy as np

from drone2d.environments.drone_2d import Drone2dNavigationEnv
from drone2d.environments.utils import distance_normalized


class Drone2dBudgetEnv(Drone2dNavigationEnv):
    """Reward approaching the recharger when the battery is low."""

    scene_defaults = (True, True, False)
    terminate_on_target = False

    def _calculate_reward(self, obs, reached_target, picked_up, delivered) -> float:
        if obs[14]:
            distance = distance_normalized(*obs[4:6], *obs[8:10])
            return float(np.exp(-self.reward_distance_beta * distance))
        return super()._calculate_reward(obs, reached_target, picked_up, delivered)
