# Lab 14: REINFORCE with Baseline for Variance Reduction

## Aim
To implement REINFORCE with a baseline to reduce policy-gradient variance.

## Objectives
- Understand the role of a baseline.
- Estimate state values using a Value Network.
- Calculate advantage and update both networks.

## Theory
REINFORCE with Baseline uses a Policy Network and a Value Network. The Value Network predicts the expected return from a state and acts as a baseline. Advantage is A_t = G_t - V(s_t). The policy is updated using the advantage, while the value network is trained to predict the return. A baseline can reduce variance without changing the expected policy gradient when it does not depend on the selected action.

## Algorithm
1. Initialize Policy Network and Value Network.
2. Generate a complete episode and store states, log probabilities and rewards.
3. Calculate discounted returns.
4. Use the Value Network to predict baseline values.
5. Calculate advantage = return - baseline.
6. Update the Policy Network using advantage-weighted log probabilities.
7. Update the Value Network using squared prediction error.

## Pseudocode
```text
START
Initialize policy network and value network
FOR each episode:
    Collect states, log probabilities and rewards
    Calculate discounted returns
    Predict baseline values V(s)
    Advantage = return - baseline
    Update policy using policy loss
    Update value network using value loss
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 14: REINFORCE with a learned baseline on custom episodes
# Install: pip install torch
import torch
import torch.nn as nn
import torch.optim as optim

class TinyEnv:
    def reset(self): self.t = 0; return [0.0, 1.0]
    def step(self, action):
        self.t += 1
        done = self.t == 3
        return [0.0, 1.0], (1.0 if action == 1 else 0.0), done

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2), nn.Softmax(dim=-1))
    def forward(self, x): return self.net(x)

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

env, policy, value = TinyEnv(), Policy(), Value()
po = optim.Adam(policy.parameters(), lr=0.01)
vo = optim.Adam(value.parameters(), lr=0.01)
gamma = 0.99

for ep in range(300):
    state = env.reset()
    states, log_probs, rewards = [], [], []
    done = False
    while not done:
        st = torch.tensor(state, dtype=torch.float32)
        dist = torch.distributions.Categorical(policy(st))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        states.append(st)
        state, reward, done = env.step(action.item())
        rewards.append(reward)
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    baseline = value(torch.stack(states))
    advantage = returns - baseline.detach()
    policy_loss = -(torch.stack(log_probs) * advantage).sum()
    value_loss = ((baseline - returns) ** 2).mean()
    po.zero_grad(); policy_loss.backward(); po.step()
    vo.zero_grad(); value_loss.backward(); vo.step()

print("Custom REINFORCE with baseline completed.")
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 14: REINFORCE with baseline on Gymnasium CartPole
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

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

env = gym.make("CartPole-v1")
policy, value = Policy(), Value()
po = optim.Adam(policy.parameters(), lr=0.001)
vo = optim.Adam(value.parameters(), lr=0.001)
gamma = 0.99

for ep in range(300):
    state, info = env.reset()
    states, log_probs, rewards = [], [], []
    while True:
        st = torch.tensor(state, dtype=torch.float32)
        dist = torch.distributions.Categorical(policy(st))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        states.append(st)
        state, reward, term, trunc, info = env.step(action.item())
        rewards.append(reward)
        if term or trunc: break
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    states_tensor = torch.stack(states)
    baseline = value(states_tensor)
    advantage = returns - baseline.detach()
    policy_loss = -(torch.stack(log_probs) * advantage).sum()
    value_loss = ((baseline - returns) ** 2).mean()
    po.zero_grad(); policy_loss.backward(); po.step()
    vo.zero_grad(); value_loss.backward(); vo.step()
    print(f"Episode {ep+1}, score={len(rewards)}")
env.close()
print("REINFORCE with baseline completed.")
```

## Conclusion
REINFORCE with Baseline used a Value Network to estimate expected returns. The advantage helped reduce variance in policy-gradient updates.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.