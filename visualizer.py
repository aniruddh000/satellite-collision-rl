import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from envs.satellite_env import SimpleSatEnv
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
st.set_page_config(page_title="Sat AI", layout="wide")

st.title("🛰️ Autonomous Satellite Collision Avoidance SaaS")
st.write("Reinforcement Learning Agent (PPO) evaluating optimal micro-maneuvers.")

if st.button("Run Live Avoidance Simulation", type="primary"):
    env = SimpleSatEnv()
    try:
        model_path = os.path.join(os.getcwd(), "src", "models", "ppo_satellite_dodger.zip")

        st.write("Looking here:", model_path)
        st.write("Exists:", os.path.exists(model_path))

        model = PPO.load(model_path)

    except FileNotFoundError:
        st.error("Model not found! Please run 'python src/train.py' first.")
        st.stop()

    obs, _ = env.reset()
    terminated = False

    sat_y_history = []
    debris_x_history = []
    debris_y_history = []

    # Run the simulation and record data
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)

        sat_y_history.append(obs[0])
        debris_x_history.append(obs[2])  # Debris distance shrinking
        debris_y_history.append(obs[3])

    # Plot the results
    fig, ax = plt.subplots(figsize=(10, 4))

    # Satellite stays at X=0, but moves up and down on Y
    ax.plot(np.zeros(len(sat_y_history)), sat_y_history, label="Satellite Evasion Path", color="green", linewidth=2)

    # Debris flies from X=10000 down to X=0
    ax.plot(debris_x_history, debris_y_history, label="Debris Path", color="red", linestyle="--")

    ax.set_xlabel("Distance to Satellite (m)")
    ax.set_ylabel("Vertical Position (m)")
    ax.set_title("Evasion Maneuver Trajectory")

    # Invert X axis so debris approaches from the right
    ax.invert_xaxis()
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    if reward > 0:
        st.success("✅ Maneuver Successful. Collision Avoided. Mission parameters maintained.")
    else:
        st.error("❌ Catastrophic Failure. Collision Detected.")