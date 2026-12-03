# Lab 11: Deep Q-Network (DQN) using a Neural Network

## Aim
To implement a Deep Q-Network using a neural network.

## Objectives
- Understand why a neural network can replace a Q-table.
- Predict Q-values for available actions.
- Train an agent using a Q-Learning target.

## Theory
A Deep Q-Network combines Q-Learning with a neural network. The network receives a state as input and predicts one Q-value for each possible action. The agent selects actions using an epsilon-greedy strategy. A basic DQN can train an online network using the target r + gamma max Q(s',a'), with no replay buffer or separate target network.

## Algorithm
1. Create the environment and neural network.
2. Observe the state and predict Q-values.
3. Select an action using epsilon-greedy.
4. Perform the action and observe reward and next state.
5. Calculate the Q-Learning target.
6. Calculate loss and update the network.
7. Repeat for many episodes.

## Pseudocode
```text
START
Initialize online Q-network
FOR each episode:
    Reset environment
    REPEAT until terminal:
        Predict Q-values for current state
        Select action using epsilon-greedy
        Take action; observe reward and next state
        Calculate target = reward + discounted max next Q
        Update network by minimizing prediction error
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 11: Basic DQN with a small custom environment
# Install: pip install torch numpy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class TinyChain:
    def reset(self):
        self.s = 0
        return np.array([0.0], dtype=np.float32)
    def step(self, action):
        self.s = min(3, self.s + (1 if action == 1 else 0))
        done = self.s == 3
        reward = 1.0 if done else -0.02
        return np.array([self.s / 3], dtype=np.float32), reward, done

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 2))
    def forward(self, x): return self.net(x)

env, model = TinyChain(), Net()
optimizer = optim.Adam(model.parameters(), lr=0.01)
gamma, epsilon = 0.9, 0.2

for ep in range(300):
    state = env.reset()
    done = False
    while not done:
        if random.random() < epsilon:
            action = random.randrange(2)
        else:
            with torch.no_grad():
                action = int(model(torch.tensor(state)).argmax())
        next_state, reward, done = env.step(action)
        s = torch.tensor(state)
        ns = torch.tensor(next_state)
        q = model(s)[action]
        with torch.no_grad():
            target = torch.tensor(reward) if done else reward + gamma * model(ns).max()
        loss = (q - target) ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        state = next_state

print("Basic DQN training completed.")
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 11: Basic DQN on Gymnasium CartPole
# Install: pip install gymnasium torch
import gymnasium as gym
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 2))
    def forward(self, x): return self.net(x)

env = gym.make("CartPole-v1")
model = QNetwork()
optimizer = optim.Adam(model.parameters(), lr=0.001)
gamma, epsilon = 0.99, 1.0

for ep in range(200):
    state, info = env.reset()
    done = False
    while not done:
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = int(model(torch.tensor(state, dtype=torch.float32)).argmax())
        ns, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        s = torch.tensor(state, dtype=torch.float32)
        nst = torch.tensor(ns, dtype=torch.float32)
        q = model(s)[action]
        with torch.no_grad():
            target = torch.tensor(reward) if terminated else reward + gamma * model(nst).max()
        loss = (q - target) ** 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        state = ns
    epsilon = max(0.05, epsilon * 0.99)
    print(f"Episode {ep+1}: reward={env._elapsed_steps}")
env.close()
print("Basic DQN training completed.")
```

## Conclusion
A DQN was implemented using a neural network to approximate action values. It can handle larger or continuous state spaces better than a simple Q-table.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.