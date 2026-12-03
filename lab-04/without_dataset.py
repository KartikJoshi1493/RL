# Lab 4: Policy Iteration and Value Iteration on a small MDP
gamma = 0.9
P = {
  0: {0: [(1.0, 1, 0.0)], 1: [(1.0, 2, 1.0)]},
  1: {0: [(1.0, 2, 2.0)], 1: [(1.0, 0, 0.0)]},
  2: {0: [(1.0, 2, 0.0)], 1: [(1.0, 2, 0.0)]}
}
terminal = {2}
# Value Iteration
V = [0.0, 0.0, 0.0]
for _ in range(1000):
    new = V.copy()
    for s in [0, 1]:
        new[s] = max(sum(p * (r + gamma * V[ns])
                         for p, ns, r in P[s][a]) for a in P[s])
    if max(abs(new[i]-V[i]) for i in range(3)) < 1e-10:
        V = new
        break
    V = new
policy = [0 if sum(p*(r+gamma*V[ns]) for p,ns,r in P[s][0]) >=
          sum(p*(r+gamma*V[ns]) for p,ns,r in P[s][1]) else 1
          for s in [0,1]] + [0]
print("Value Iteration values:", V)
print("Greedy policy:", policy)
