# Lab 3: Policy Evaluation on a small known MDP
gamma, theta = 0.9, 1e-8
# State 0 -> state 1 with reward 1; state 1 -> terminal with reward 2
transitions = {0: [(1.0, 1, 1.0)], 1: [(1.0, 2, 0.0)]}
V = {0: 0.0, 1: 0.0, 2: 0.0}
terminal = {2}

while True:
    delta = 0.0
    for s in [0, 1]:
        old = V[s]
        V[s] = sum(p * (r + gamma * V[next_s])
                   for p, next_s, r in transitions[s])
        delta = max(delta, abs(old - V[s]))
    if delta < theta:
        break

print("State values:", V)
