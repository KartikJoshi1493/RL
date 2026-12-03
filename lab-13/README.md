# Lab 13: Policy Gradient using the REINFORCE Algorithm

## Aim
To implement the REINFORCE Policy Gradient algorithm.

## Objectives
- Understand policy-based learning.
- Generate action probabilities using a policy network.
- Update the policy using returns from complete episodes.

## Theory
REINFORCE is a Monte Carlo Policy Gradient algorithm. Instead of learning action values directly, it learns a stochastic policy that gives probabilities for actions. The agent completes an episode, calculates discounted returns and updates the policy. A common loss is -G_t log pi(a_t|s_t).

## Algorithm
1. Initialize a policy neural network.
2. Reset the environment and observe the state.
3. Calculate action probabilities and sample an action.
4. Store the selected action's log probability and reward.
5. Continue until the episode ends.
6. Calculate discounted returns.
7. Calculate policy loss and update the network.

## Pseudocode
```text
START
Initialize policy network
FOR each episode:
    Reset environment
    Collect states, selected-action log probabilities and rewards
    Continue until terminal
    Calculate discounted returns
    Calculate loss = -sum(log_probability * return)
    Update policy network
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 13: REINFORCE on a tiny custom episodic environment
# Install: pip install torch numpy
import random
import torch
import torch.nn as nn
import torch.optim as optim

class TinyEpisode:
    def reset(self): self.step_no = 0; return [0.0, 1.0]
    def step(self, action):
        self.step_no += 1
        done = self.step_no >= 3
        reward = 1.0 if action == 1 else 0.0
        return [0.0, 1.0], reward, done

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2), nn.Softmax(dim=-1))
    def forward(self, x): return self.net(x)

env, policy = TinyEpisode(), Policy()
optimizer = optim.Adam(policy.parameters(), lr=0.01)
gamma = 0.99

for ep in range(300):
    state = env.reset()
    log_probs, rewards = [], []
    done = False
    while not done:
        probs = policy(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, done = env.step(action.item())
        rewards.append(reward)
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    loss = torch.stack([-lp * g for lp, g in zip(log_probs, returns)]).sum()
    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("Custom REINFORCE training completed.")
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 13: REINFORCE on Gymnasium CartPole
# Install: pip install gymnasium torch
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                                 nn.Linear(64, 2), nn.Softmax(dim=-1))
    def forward(self, x): return self.net(x)

env, policy = gym.make("CartPole-v1"), Policy()
optimizer = optim.Adam(policy.parameters(), lr=0.001)
gamma = 0.99

for ep in range(300):
    state, info = env.reset()
    log_probs, rewards = [], []
    while True:
        probs = policy(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, term, trunc, info = env.step(action.item())
        rewards.append(reward)
        if term or trunc: break
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    # Normalize returns for numerically steadier updates
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
    loss = torch.stack([-lp * g for lp, g in zip(log_probs, returns)]).sum()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"Episode {ep+1}, score={len(rewards)}")
env.close()
print("REINFORCE training completed.")
```

## Conclusion
REINFORCE directly learned a stochastic policy using complete episode returns and policy-gradient updates.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.