# Lab 8: Compare Monte Carlo, TD(0), and TD(lambda)
import random

gamma, alpha, lam, episodes = 1.0, 0.1, 0.8, 3000
V_mc = [0.0] * 7
V_td = [0.0] * 7
V_lam = [0.0] * 7

for v in (V_mc, V_td, V_lam):
    for s in range(1, 6):
        v[s] = 0.5

for ep in range(episodes):
    # Random walk from centre state 3 to terminal 0 or 6
    s, path = 3, [3]
    while s not in (0, 6):
        s += random.choice([-1, 1])
        path.append(s)

    # Monte Carlo update: full return for each visited state
    for t, st in enumerate(path[:-1]):
        G = 1.0 if path[-1] == 6 else 0.0
        V_mc[st] += alpha * (G - V_mc[st])

    # TD(0) and TD(lambda) updates on the same sampled path
    elig = [0.0] * 7
    for t in range(len(path) - 1):
        st, ns = path[t], path[t + 1]
        r = 1.0 if ns == 6 else 0.0
        delta = r + gamma * V_td[ns] - V_td[st]
        V_td[st] += alpha * delta

        delta_l = r + gamma * V_lam[ns] - V_lam[st]
        elig[st] += 1.0
        for x in range(1, 6):
            V_lam[x] += alpha * delta_l * elig[x]
            elig[x] *= gamma * lam

print("MC:", V_mc)
print("TD(0):", V_td)
print("TD(lambda):", V_lam)
