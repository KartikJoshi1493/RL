# Lab 5: First-Visit Monte Carlo Prediction
import random
gamma = 0.9
episodes = 500
returns_sum, returns_count = {}, {}
V = {}

for _ in range(episodes):
    # A tiny episodic chain: A -> B -> Terminal
    episode = [("A", 0), ("B", 1)]
    G = 0
    returns = [0] * len(episode)
    for t in reversed(range(len(episode))):
        G = episode[t][1] + gamma * G
        returns[t] = G
    visited = set()
    for (state, reward), G in zip(episode, returns):
        if state not in visited:
            visited.add(state)
            returns_sum[state] = returns_sum.get(state, 0.0) + G
            returns_count[state] = returns_count.get(state, 0) + 1
            V[state] = returns_sum[state] / returns_count[state]

print("Estimated state values:", V)
