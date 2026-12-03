# Lab 6: Monte Carlo Control using Epsilon-Greedy Policy

## Aim
To implement Monte Carlo Control with an Epsilon-Greedy policy.

## Objectives
- Estimate action values Q(s,a).
- Balance exploration and exploitation.
- Improve the policy using sampled episode returns.

## Theory
Monte Carlo Control learns action values from complete episodes and improves the policy. Epsilon-Greedy selects a random action with probability epsilon and a best-known action otherwise. Exploration tries new actions; exploitation uses the current best action. Q(s,a) is estimated by averaging returns for a state-action pair.

## Algorithm
1. Initialize Q-values for state-action pairs.
2. Generate an episode using an epsilon-greedy policy.
3. Calculate returns for each step.
4. Update Q(s,a) using the average return.
5. Make the policy epsilon-greedy with respect to the updated Q-values.

## Pseudocode
```text
START
Initialize Q(s,a)
REPEAT for each episode:
    Generate episode using epsilon-greedy policy
    Calculate returns backwards
    Update Q(s,a) from observed returns
    Improve epsilon-greedy policy
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 6: Monte Carlo Control with epsilon-greedy
import random
from collections import defaultdict

actions = [0, 1]  # 0 = left, 1 = right
Q = defaultdict(float)
returns_sum, returns_count = defaultdict(float), defaultdict(int)
epsilon, gamma = 0.2, 0.9

def choose_action(state):
    if random.random() < epsilon:
        return random.choice(actions)
    return max(actions, key=lambda a: Q[(state, a)])

for _ in range(1000):
    # Simple episode with a terminal reward
    s, episode = 0, []
    while s < 2:
        a = choose_action(s)
        ns = min(2, s + (1 if a == 1 else 0))
        r = 1.0 if ns == 2 else -0.1
        episode.append((s, a, r))
        s = ns
    G, seen = 0.0, set()
    for s, a, r in reversed(episode):
        G = r + gamma * G
        if (s, a) not in seen:
            seen.add((s, a))
            returns_sum[(s, a)] += G
            returns_count[(s, a)] += 1
            Q[(s, a)] = returns_sum[(s, a)] / returns_count[(s, a)]

print("Learned Q values:", dict(Q))
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 6: Monte Carlo Control on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random
from collections import defaultdict

env = gym.make("FrozenLake-v1", is_slippery=False)
Q = defaultdict(float)
returns_sum, returns_count = defaultdict(float), defaultdict(int)
epsilon, gamma = 0.1, 0.99

def choose(s):
    if random.random() < epsilon:
        return env.action_space.sample()
    return max(range(env.action_space.n), key=lambda a: Q[(s, a)])

for ep in range(5000):
    s, info = env.reset()
    episode = []
    while True:
        a = choose(s)
        ns, r, term, trunc, info = env.step(a)
        episode.append((s, a, r))
        s = ns
        if term or trunc:
            break
    G, seen = 0.0, set()
    for s, a, r in reversed(episode):
        G = r + gamma * G
        if (s, a) not in seen:
            seen.add((s, a))
            returns_sum[(s, a)] += G
            returns_count[(s, a)] += 1
            Q[(s, a)] = returns_sum[(s, a)] / returns_count[(s, a)]

print("Learned state-action entries:", len(Q))
env.close()
```

## Conclusion
Monte Carlo Control learned action values from complete episodes and used an epsilon-greedy policy to balance exploration and exploitation.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.