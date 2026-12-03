# Lab 6: Monte Carlo Control with epsilon-greedy
import random
from collections import defaultdict

actions = [0, 1]  # 0 = left, 1 = right
Q = defaultdict(float)
returns_sum, returns_count = defaultdict(float), defaultdict(int)
epsilon, gamma = 0.2, 0.9

def choose_action(state):
    if random.random() < epsilon:
        return random.choice(actions)
    return max(actions, key=lambda a: Q[(state, a)])

for _ in range(1000):
    # Simple episode with a terminal reward
    s, episode = 0, []
    while s < 2:
        a = choose_action(s)
        ns = min(2, s + (1 if a == 1 else 0))
        r = 1.0 if ns == 2 else -0.1
        episode.append((s, a, r))
        s = ns
    G, seen = 0.0, set()
    for s, a, r in reversed(episode):
        G = r + gamma * G
        if (s, a) not in seen:
            seen.add((s, a))
            returns_sum[(s, a)] += G
            returns_count[(s, a)] += 1
            Q[(s, a)] = returns_sum[(s, a)] / returns_count[(s, a)]

print("Learned Q values:", dict(Q))
