# Lab 3: Policy Evaluation on Gymnasium FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=False)
P = env.unwrapped.P
nS, nA, gamma, theta = env.observation_space.n, env.action_space.n, 0.99, 1e-10
V = [0.0] * nS
policy = [0] * nS  # Fixed policy: always choose action 0

while True:
    delta = 0.0
    for s in range(nS):
        old = V[s]
        V[s] = sum(prob * (reward + gamma * V[next_s] * (not done))
                   for prob, next_s, reward, done in P[s][policy[s]])
        delta = max(delta, abs(old - V[s]))
    if delta < theta:
        break

print("Policy values:", V)
env.close()
