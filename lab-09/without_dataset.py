# Lab 9: SARSA on a small chain environment
import random
Q = [[0.0, 0.0] for _ in range(3)]  # states 0,1,2; actions 0=stay, 1=move right
alpha, gamma, epsilon = 0.1, 0.9, 0.1

def choose(s):
    if random.random() < epsilon:
        return random.randrange(2)
    return max(range(2), key=lambda a: Q[s][a])

for ep in range(1000):
    s = 0
    a = choose(s)
    while s < 2:
        ns = min(2, s + (1 if a == 1 else 0))
        r = 1.0 if ns == 2 else -0.05
        na = choose(ns) if ns < 2 else 0
        target = r if ns == 2 else r + gamma * Q[ns][na]
        Q[s][a] += alpha * (target - Q[s][a])
        s, a = ns, na

print("SARSA Q-table:", Q)
