# Lab 5: Monte Carlo Prediction for State-Value Estimation

## Aim
To estimate state values using Monte Carlo Prediction.

## Objectives
- Generate complete episodes.
- Calculate discounted returns.
- Estimate state values by averaging observed returns.

## Theory
Monte Carlo Prediction estimates a state's value from returns collected in complete episodes. It does not need transition probabilities. The return is G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . First-Visit Monte Carlo updates a state using its first occurrence in an episode.

## Algorithm
1. Initialize a return list for every state.
2. Generate an episode using a policy.
3. Calculate returns backwards from the end of the episode.
4. For each state, use only its first occurrence in that episode.
5. Update its value using the average of observed returns.

## Pseudocode
```text
START
Initialize returns for each state
Generate a complete episode
Calculate G_t backwards for each time step
FOR each first-visited state in the episode:
    Add its return to that state's return list
    V(s) = average of stored returns
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 5: First-Visit Monte Carlo Prediction
import random
gamma = 0.9
episodes = 500
returns_sum, returns_count = {}, {}
V = {}

for _ in range(episodes):
    # A tiny episodic chain: A -> B -> Terminal
    episode = [("A", 0), ("B", 1)]
    G = 0
    returns = [0] * len(episode)
    for t in reversed(range(len(episode))):
        G = episode[t][1] + gamma * G
        returns[t] = G
    visited = set()
    for (state, reward), G in zip(episode, returns):
        if state not in visited:
            visited.add(state)
            returns_sum[state] = returns_sum.get(state, 0.0) + G
            returns_count[state] = returns_count.get(state, 0) + 1
            V[state] = returns_sum[state] / returns_count[state]

print("Estimated state values:", V)
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 5: Monte Carlo prediction on Gymnasium Blackjack
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
from collections import defaultdict

env = gym.make("Blackjack-v1")
gamma, episodes = 1.0, 20000
returns_sum, returns_count = defaultdict(float), defaultdict(int)
V = {}

for ep in range(episodes):
    state, info = env.reset()
    episode = []
    while True:
        action = env.action_space.sample()  # Random policy
        next_state, reward, terminated, truncated, info = env.step(action)
        episode.append((state, reward))
        state = next_state
        if terminated or truncated:
            break
    G, seen = 0.0, set()
    returns = [0.0] * len(episode)
    for t in reversed(range(len(episode))):
        G = episode[t][1] + gamma * G
        returns[t] = G
    for (s, r), G in zip(episode, returns):
        if s not in seen:
            seen.add(s)
            returns_sum[s] += G
            returns_count[s] += 1
            V[s] = returns_sum[s] / returns_count[s]

print("Estimated values for visited states:", len(V))
env.close()
```

## Conclusion
Monte Carlo Prediction estimated state values by averaging returns from complete episodes. It learned from experience without requiring a transition model.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.