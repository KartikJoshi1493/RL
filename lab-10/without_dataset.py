# Lab 10: Q-Learning on a small chain environment
import random
Q = [[0.0, 0.0] for _ in range(3)]
alpha, gamma, epsilon = 0.1, 0.9, 0.1

for ep in range(1000):
    s = 0
    while s < 2:
        a = random.randrange(2) if random.random() < epsilon else max(
            range(2), key=lambda x: Q[s][x])
        ns = min(2, s + (1 if a == 1 else 0))
        r = 1.0 if ns == 2 else -0.05
        target = r if ns == 2 else r + gamma * max(Q[ns])
        Q[s][a] += alpha * (target - Q[s][a])
        s = ns

print("Q-Learning Q-table:", Q)
