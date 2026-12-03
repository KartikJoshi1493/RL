# Lab 7: TD(0) prediction on FrozenLake using a random policy
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
V = [0.0] * env.observation_space.n
alpha, gamma = 0.1, 0.99

for episode in range(5000):
    s, info = env.reset()
    while True:
        a = env.action_space.sample()
        ns, r, term, trunc, info = env.step(a)
        target = r if term else r + gamma * V[ns]
        V[s] += alpha * (target - V[s])
        s = ns
        if term or trunc:
            break

print("TD(0) state values:", V)
env.close()
