# Lab 9: SARSA on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import numpy as np
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.99, 0.1

def choose(s):
    if random.random() < epsilon:
        return env.action_space.sample()
    return int(np.argmax(Q[s]))

for ep in range(5000):
    s, info = env.reset()
    a = choose(s)
    while True:
        ns, r, term, trunc, info = env.step(a)
        na = choose(ns) if not (term or trunc) else 0
        target = r if (term or trunc) else r + gamma * Q[ns, na]
        Q[s, a] += alpha * (target - Q[s, a])
        s, a = ns, na
        if term or trunc:
            break

print("SARSA Q-table:\n", Q)
env.close()
