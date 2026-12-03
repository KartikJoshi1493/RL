# Lab 7: Temporal Difference Learning – TD(0) Prediction

## Aim
To implement the TD(0) Prediction algorithm.

## Objectives
- Understand one-step Temporal Difference learning.
- Update values after each transition.
- Calculate the TD error.

## Theory
TD(0) updates a state value after every step. It uses the immediate reward and the current estimate of the next state's value. The update is V(s) = V(s) + alpha [r + gamma V(s') - V(s)]. The expression inside brackets is the TD error. TD learning uses bootstrapping because it learns from another current estimate.

## Algorithm
1. Initialize state values.
2. Start an episode and observe state s.
3. Take action and observe reward r and next state s'.
4. Calculate TD error = r + gamma V(s') - V(s).
5. Update V(s) using the learning rate.
6. Continue until the episode ends.

## Pseudocode
```text
START
Initialize V(s)
FOR each episode:
    Observe starting state s
    REPEAT until terminal:
        Take action; observe r and next state s'
        TD_error = r + gamma*V(s') - V(s)
        V(s) = V(s) + alpha*TD_error
        s = s'
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 7: TD(0) prediction on a small random walk
import random
V = {0: 0.0, 1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.0}
alpha, gamma = 0.1, 1.0

for episode in range(1000):
    s = 2
    while s not in (0, 5):
        ns = s + random.choice([-1, 1])
        reward = 1.0 if ns == 5 else 0.0
        td_error = reward + gamma * V[ns] - V[s]
        V[s] += alpha * td_error
        s = ns

print("Learned state values:", V)
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 7: TD(0) prediction on FrozenLake using a random policy
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
V = [0.0] * env.observation_space.n
alpha, gamma = 0.1, 0.99

for episode in range(5000):
    s, info = env.reset()
    while True:
        a = env.action_space.sample()
        ns, r, term, trunc, info = env.step(a)
        target = r if term else r + gamma * V[ns]
        V[s] += alpha * (target - V[s])
        s = ns
        if term or trunc:
            break

print("TD(0) state values:", V)
env.close()
```

## Conclusion
TD(0) updated state values after each transition using a one-step target. It did not need to wait for the complete episode.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.