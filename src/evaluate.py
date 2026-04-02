import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from stable_baselines3 import PPO
from envs.satellite_env import SimpleSatEnv

env = SimpleSatEnv()
# Load the model from the models folder
model = PPO.load("models/ppo_satellite_dodger")

obs, info = env.reset()
terminated = False

print(f"Incoming Debris detected at Y-offset: {obs[3]:.2f}m")

step_count = 0
while not terminated:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    step_count += 1

    action_name = ["Coast", "Thrust UP", "Thrust DOWN"][action]
    if action != 0:
        print(f"Step {step_count} | AI Decision: {action_name} | Sat Y: {obs[0]:.2f}m | Debris Dist: {obs[2]:.2f}m")

if reward > 0:
    print(f"\nSUCCESS: Collision avoided! Final orbital deviation: {obs[0]:.2f}m")
else:
    print("\nFAILURE: Satellite destroyed.")