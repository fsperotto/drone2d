import numpy as np

from drone2d.environments.drone_2d_budget import Drone2dBudgetEnv
from drone2d.environments.utils import distance_normalized


class Drone2dBudgetPackageEnv(Drone2dBudgetEnv):
    """Reward pickup and delivery while prioritizing a low battery."""

    scene_defaults = (True, True, True)

    def _calculate_reward(self, obs, reached_target, picked_up, delivered) -> float:
        if obs[14] or not self.package_enabled:
            return super()._calculate_reward(obs, reached_target, picked_up, delivered)
        if picked_up:
            return self.reward_package
        if delivered:
            return self.reward_goal
        if not obs[13]:
            destination = obs[11:13]
        elif self.target_enabled:
            destination = obs[6:8]
        else:
            return 0.0
        distance = distance_normalized(*obs[4:6], *destination)
        return float(np.exp(-self.reward_distance_beta * distance))
