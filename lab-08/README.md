# Lab 8: Comparison of TD(0), TD(lambda) and Monte Carlo

## Aim
To implement and compare TD(0), TD(lambda) and Monte Carlo learning.

## Objectives
- Understand the update timing of the three methods.
- Understand bootstrapping and eligibility traces.
- Compare how each method uses rewards.

## Theory
Monte Carlo waits until an episode ends and uses the full sampled return. TD(0) updates after one step using the next state's current value. TD(lambda) uses eligibility traces to assign credit to recently visited states. Lambda controls how quickly the traces decay. TD(lambda) combines information from different step lengths.

## Algorithm
1. Initialize value estimates for all methods.
2. Generate episodes using the same environment and policy.
3. For Monte Carlo, calculate complete returns and update after the episode.
4. For TD(0), update after each transition.
5. For TD(lambda), update eligibility traces and values at each transition.
6. Compare the learned values or prediction errors.

## Pseudocode
```text
START
Initialize V_MC, V_TD0, V_TDlambda
FOR each episode:
    Generate episode
    Update MC using complete returns
    Update TD(0) after every transition
    Update eligibility traces and TD(lambda) values
Compare results
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 8: Compare Monte Carlo, TD(0), and TD(lambda)
import random

gamma, alpha, lam, episodes = 1.0, 0.1, 0.8, 3000
V_mc = [0.0] * 7
V_td = [0.0] * 7
V_lam = [0.0] * 7

for v in (V_mc, V_td, V_lam):
    for s in range(1, 6):
        v[s] = 0.5

for ep in range(episodes):
    # Random walk from centre state 3 to terminal 0 or 6
    s, path = 3, [3]
    while s not in (0, 6):
        s += random.choice([-1, 1])
        path.append(s)

    # Monte Carlo update: full return for each visited state
    for t, st in enumerate(path[:-1]):
        G = 1.0 if path[-1] == 6 else 0.0
        V_mc[st] += alpha * (G - V_mc[st])

    # TD(0) and TD(lambda) updates on the same sampled path
    elig = [0.0] * 7
    for t in range(len(path) - 1):
        st, ns = path[t], path[t + 1]
        r = 1.0 if ns == 6 else 0.0
        delta = r + gamma * V_td[ns] - V_td[st]
        V_td[st] += alpha * delta

        delta_l = r + gamma * V_lam[ns] - V_lam[st]
        elig[st] += 1.0
        for x in range(1, 6):
            V_lam[x] += alpha * delta_l * elig[x]
            elig[x] *= gamma * lam

print("MC:", V_mc)
print("TD(0):", V_td)
print("TD(lambda):", V_lam)
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 8: Compare MC and TD(0) estimates on FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym
import random

env = gym.make("FrozenLake-v1", is_slippery=False)
n = env.observation_space.n
V_mc, V_td = [0.0]*n, [0.0]*n
alpha, gamma = 0.1, 0.99

for ep in range(5000):
    s, info = env.reset()
    trajectory = []
    while True:
        a = env.action_space.sample()
        ns, r, term, trunc, info = env.step(a)
        trajectory.append((s, r, ns, term or trunc))
        target = r if term else r + gamma * V_td[ns]
        V_td[s] += alpha * (target - V_td[s])
        s = ns
        if term or trunc:
            break
    G = 0.0
    for s, r, ns, done in reversed(trajectory):
        G = r + gamma * G
        V_mc[s] += alpha * (G - V_mc[s])

print("MC values:", V_mc)
print("TD(0) values:", V_td)
print("Note: this practical compares MC and TD(0); Lab 8 custom version also demonstrates TD(lambda).")
env.close()
```

## Conclusion
Monte Carlo, TD(0) and TD(lambda) were compared. Monte Carlo uses complete returns, TD(0) uses one-step bootstrapping, and TD(lambda) uses eligibility traces.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.