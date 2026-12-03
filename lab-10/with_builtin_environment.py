# Lab 10: Q-Learning on FrozenLake
# Install: pip install "gymnasium[toy-text]" numpy
import gymnasium as gym
import numpy as np
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.99, 0.1

for ep in range(5000):
    s, info = env.reset()
    while True:
        a = random.randrange(env.action_space.n) if random.random() < epsilon else int(np.argmax(Q[s]))
        ns, r, term, trunc, info = env.step(a)
        target = r if (term or trunc) else r + gamma * np.max(Q[ns])
        Q[s, a] += alpha * (target - Q[s, a])
        s = ns
        if term or trunc:
            break

print("Q-Learning Q-table:\n", Q)
env.close()
