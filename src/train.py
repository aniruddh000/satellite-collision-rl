import sys
import os

# Adds the root project directory to Python's path so it can find the 'envs' folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from stable_baselines3 import PPO
from envs.satellite_env import SimpleSatEnv

# Ensure the models directory exists
os.makedirs("models", exist_ok=True)

env = SimpleSatEnv()
model = PPO("MlpPolicy", env, verbose=1)

print("Starting training...")
model.learn(total_timesteps=50000)

# Save the model
model.save("models/ppo_satellite_dodger")
print("Training complete! Model saved to the 'models' folder.")