# Lab 8: Compare MC and TD(0) estimates on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
n = env.observation_space.n
V_mc, V_td = [0.0]*n, [0.0]*n
alpha, gamma = 0.1, 0.99

for ep in range(5000):
    s, info = env.reset()
    trajectory = []
    while True:
        a = env.action_space.sample()
        ns, r, term, trunc, info = env.step(a)
        trajectory.append((s, r, ns, term or trunc))
        target = r if term else r + gamma * V_td[ns]
        V_td[s] += alpha * (target - V_td[s])
        s = ns
        if term or trunc:
            break
    G = 0.0
    for s, r, ns, done in reversed(trajectory):
        G = r + gamma * G
        V_mc[s] += alpha * (G - V_mc[s])

print("MC values:", V_mc)
print("TD(0) values:", V_td)
print("Note: this practical compares MC and TD(0); Lab 8 custom version also demonstrates TD(lambda).")
env.close()
