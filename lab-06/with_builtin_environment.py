# Lab 6: Monte Carlo Control on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random
from collections import defaultdict

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = defaultdict(float)
returns_sum, returns_count = defaultdict(float), defaultdict(int)
epsilon, gamma = 0.1, 0.99

def choose(s):
    if random.random() < epsilon:
        return env.action_space.sample()
    return max(range(env.action_space.n), key=lambda a: Q[(s, a)])

for ep in range(5000):
    s, info = env.reset()
    episode = []
    while True:
        a = choose(s)
        ns, r, term, trunc, info = env.step(a)
        episode.append((s, a, r))
        s = ns
        if term or trunc:
            break
    G, seen = 0.0, set()
    for s, a, r in reversed(episode):
        G = r + gamma * G
        if (s, a) not in seen:
            seen.add((s, a))
            returns_sum[(s, a)] += G
            returns_count[(s, a)] += 1
            Q[(s, a)] = returns_sum[(s, a)] / returns_count[(s, a)]

print("Learned state-action entries:", len(Q))
env.close()
