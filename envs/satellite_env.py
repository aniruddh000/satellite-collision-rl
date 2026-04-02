import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SimpleSatEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sat_y = 0.0
        self.sat_vy = 0.0

        self.debris_x = 10000.0
        self.debris_y = np.random.uniform(-50.0, 50.0)
        self.debris_vx = -7000.0

        self.time_step = 0.1
        self.fuel_used = 0

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([self.sat_y, self.sat_vy, self.debris_x, self.debris_y], dtype=np.float32)

    def step(self, action):
        thrust_power = 5.0

        if action == 1:
            self.sat_vy += thrust_power
            self.fuel_used += 1
        elif action == 2:
            self.sat_vy -= thrust_power
            self.fuel_used += 1

        self.sat_y += self.sat_vy * self.time_step
        self.debris_x += self.debris_vx * self.time_step

        distance = np.sqrt(self.debris_x ** 2 + (self.sat_y - self.debris_y) ** 2)

        terminated = False
        reward = 0.0

        if distance < 10.0:
            reward = -1000.0
            terminated = True
        elif self.debris_x < 0:
            reward = 100.0
            reward -= abs(self.sat_y) * 0.1
            reward -= self.fuel_used * 0.5
            terminated = True
        else:
            reward = -0.01

        return self._get_obs(), reward, terminated, False, {}

