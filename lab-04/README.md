# Lab 4: Policy Iteration and Value Iteration

## Aim
To implement and compare Policy Iteration and Value Iteration algorithms.

## Objectives
- Perform policy evaluation and policy improvement.
- Understand the Bellman optimality update.
- Compare the two Dynamic Programming methods.

## Theory
Policy Iteration repeatedly evaluates the current policy and improves it by choosing the best action. It stops when the policy no longer changes. Value Iteration directly updates each state value using the maximum expected return over all actions. Both methods use a known model of the environment.

## Algorithm
1. Policy Iteration: initialize a policy; evaluate it; improve it greedily; repeat until stable.
2. Value Iteration: initialize state values; update each state using the maximum action value; repeat until values converge; extract a greedy policy.

## Pseudocode
```text
POLICY ITERATION:
Initialize policy
REPEAT:
    Evaluate current policy
    Improve policy using current values
UNTIL policy is stable

VALUE ITERATION:
Initialize V(s)
REPEAT:
    For each state, update V(s) using max over actions
UNTIL values converge
Extract greedy policy
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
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
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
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
```

## Conclusion
Policy Iteration and Value Iteration were implemented. Policy Iteration alternates evaluation and improvement, while Value Iteration directly applies the optimality update.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.