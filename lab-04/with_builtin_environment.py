# Lab 4: Value Iteration on Gymnasium FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=False)
P = env.unwrapped.P
nS, nA, gamma, theta = env.observation_space.n, env.action_space.n, 0.99, 1e-10
V = [0.0] * nS

while True:
    delta = 0.0
    for s in range(nS):
        old = V[s]
        action_values = []
        for a in range(nA):
            value = sum(p * (r + gamma * V[ns] * (not done))
                        for p, ns, r, done in P[s][a])
            action_values.append(value)
        V[s] = max(action_values)
        delta = max(delta, abs(old - V[s]))
    if delta < theta:
        break

policy = [max(range(nA), key=lambda a: sum(
    p * (r + gamma * V[ns] * (not done))
    for p, ns, r, done in P[s][a])) for s in range(nS)]
print("Values:", V)
print("Greedy policy:", policy)
env.close()
