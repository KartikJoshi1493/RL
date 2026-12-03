# Lab 3: Dynamic Programming – Policy Evaluation

## Aim
To implement Policy Evaluation using Dynamic Programming.

## Objectives
- Understand a fixed policy.
- Estimate the value of each state.
- Apply the Bellman expectation equation repeatedly.

## Theory
Policy Evaluation calculates how good each state is when the agent follows a fixed policy. It updates the state-value function until the values become stable. It uses the Bellman expectation equation: V(s) = sum over actions and next states of pi(a|s) P(s'|s,a) [R + gamma V(s')]. Dynamic Programming requires a known environment model.

## Algorithm
1. Initialize the value of every state.
2. Choose a fixed policy.
3. For each state, calculate the expected reward plus discounted next-state value.
4. Update the state's value.
5. Repeat until the largest change is smaller than a chosen threshold.

## Pseudocode
```text
START
Initialize V(s) = 0 for all states
REPEAT:
    delta = 0
    FOR each non-terminal state:
        old_value = V(s)
        V(s) = expected return under fixed policy
        delta = max(delta, abs(old_value - V(s)))
UNTIL delta < threshold
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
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
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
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
```

## Conclusion
Policy Evaluation estimated the state values for a fixed policy by repeatedly applying the Bellman expectation equation until convergence.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.