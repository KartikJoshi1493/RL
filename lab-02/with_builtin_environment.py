# Lab 2: Grid World using Gymnasium FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="ansi")
state, info = env.reset(seed=7)
print(env.render())

for action in [2, 2, 1, 1]:  # RIGHT, RIGHT, DOWN, DOWN
    state, reward, terminated, truncated, info = env.step(action)
    print("State:", state, "Reward:", reward)
    print(env.render())
    if terminated or truncated:
        break
env.close()
