# Lab 10: Q-Learning and Comparison with SARSA

## Aim
To implement Q-Learning and compare it with SARSA.

## Objectives
- Learn the Q-Learning update rule.
- Understand off-policy learning.
- Compare the target used by Q-Learning and SARSA.

## Theory
Q-Learning is an off-policy Temporal Difference control algorithm. It updates the current state-action value using the maximum estimated action value in the next state. Its update is Q(s,a) = Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]. Unlike SARSA, it does not use the next action actually selected by the behaviour policy.

## Algorithm
1. Initialize Q-values.
2. Observe state and select an action using epsilon-greedy.
3. Perform the action and observe reward and next state.
4. Find the maximum Q-value in the next state.
5. Update Q(s,a) using the maximum next-state value.
6. Repeat until the episode ends.

## Pseudocode
```text
START
Initialize Q(s,a)
FOR each episode:
    Observe state s
    REPEAT until terminal:
        Choose action a using epsilon-greedy
        Take action; observe r and s'
        best = max Q(s', all actions)
        Q(s,a) = Q(s,a) + alpha*[r + gamma*best - Q(s,a)]
        s = s'
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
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
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 10: Q-Learning on FrozenLake
# Install: pip install "gymnasium[toy-text]" numpy
import gymnasium as gym
import numpy as np
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, epsilon = 0.1, 0.99, 0.1

for ep in range(5000):
    s, info = env.reset()
    while True:
        a = random.randrange(env.action_space.n) if random.random() < epsilon else int(np.argmax(Q[s]))
        ns, r, term, trunc, info = env.step(a)
        target = r if (term or trunc) else r + gamma * np.max(Q[ns])
        Q[s, a] += alpha * (target - Q[s, a])
        s = ns
        if term or trunc:
            break

print("Q-Learning Q-table:\n", Q)
env.close()
```

## Conclusion
Q-Learning learned action values using the maximum next-state Q-value. It is off-policy and was compared with on-policy SARSA.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.