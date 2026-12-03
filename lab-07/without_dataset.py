# Lab 7: TD(0) prediction on a small random walk
import random
V = {0: 0.0, 1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.0}
alpha, gamma = 0.1, 1.0

for episode in range(1000):
    s = 2
    while s not in (0, 5):
        ns = s + random.choice([-1, 1])
        reward = 1.0 if ns == 5 else 0.0
        td_error = reward + gamma * V[ns] - V[s]
        V[s] += alpha * td_error
        s = ns

print("Learned state values:", V)
