# Lab 9: SARSA Algorithm for Reinforcement Learning

## Aim
To implement the SARSA algorithm for learning action values.

## Objectives
- Learn the SARSA update rule.
- Understand on-policy learning.
- Use an epsilon-greedy policy to select actions.

## Theory
SARSA stands for State, Action, Reward, State, Action. It is an on-policy Temporal Difference control algorithm. It updates Q(s,a) using the next action actually selected by the current policy. Its update is Q(s,a) = Q(s,a) + alpha [r + gamma Q(s',a') - Q(s,a)].

## Algorithm
1. Initialize Q-values.
2. Observe the current state and select action using epsilon-greedy.
3. Perform the action and observe reward and next state.
4. Select the next action using the same policy.
5. Update Q(s,a) using Q(s',a').
6. Move to the next state-action pair and repeat.

## Pseudocode
```text
START
Initialize Q(s,a)
Observe state s; choose action a
REPEAT until terminal:
    Take a; observe r and s'
    Choose a' from s' using epsilon-greedy
    Q(s,a) = Q(s,a) + alpha*[r + gamma*Q(s',a') - Q(s,a)]
    s = s'; a = a'
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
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
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 9: SARSA on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import numpy as np
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.99, 0.1

def choose(s):
    if random.random() < epsilon:
        return env.action_space.sample()
    return int(np.argmax(Q[s]))

for ep in range(5000):
    s, info = env.reset()
    a = choose(s)
    while True:
        ns, r, term, trunc, info = env.step(a)
        na = choose(ns) if not (term or trunc) else 0
        target = r if (term or trunc) else r + gamma * Q[ns, na]
        Q[s, a] += alpha * (target - Q[s, a])
        s, a = ns, na
        if term or trunc:
            break

print("SARSA Q-table:\n", Q)
env.close()
```

## Conclusion
SARSA learned action values using the action actually selected by its current policy. It is an on-policy TD control method.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.