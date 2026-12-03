# Lab 5: Monte Carlo prediction on Gymnasium Blackjack
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
from collections import defaultdict

env = gym.make("Blackjack-v1")
gamma, episodes = 1.0, 20000
returns_sum, returns_count = defaultdict(float), defaultdict(int)
V = {}

for ep in range(episodes):
    state, info = env.reset()
    episode = []
    while True:
        action = env.action_space.sample()  # Random policy
        next_state, reward, terminated, truncated, info = env.step(action)
        episode.append((state, reward))
        state = next_state
        if terminated or truncated:
            break
    G, seen = 0.0, set()
    returns = [0.0] * len(episode)
    for t in reversed(range(len(episode))):
        G = episode[t][1] + gamma * G
        returns[t] = G
    for (s, r), G in zip(episode, returns):
        if s not in seen:
            seen.add(s)
            returns_sum[s] += G
            returns_count[s] += 1
            V[s] = returns_sum[s] / returns_count[s]

print("Estimated values for visited states:", len(V))
env.close()
