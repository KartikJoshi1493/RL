# Lab 12: Experience Replay and Target Network in DQN

## Aim
To improve DQN using Experience Replay and a Target Network.

## Objectives
- Store transitions in replay memory.
- Train using random mini-batches.
- Use a separate target network for stable target values.

## Theory
Experience Replay stores transitions (state, action, reward, next state, done) in a replay buffer. The agent samples random mini-batches from this buffer to reduce correlation between consecutive experiences. A Target Network calculates learning targets and is updated periodically from the online network. The target is y = r + gamma(1-done) max Q_target(s',a').

## Algorithm
1. Create online and target networks with the same initial weights.
2. Create a replay buffer.
3. Interact with the environment and store each transition.
4. Sample a random mini-batch when enough transitions are available.
5. Calculate targets using the target network.
6. Train the online network using the loss.
7. Periodically copy online weights to the target network.

## Pseudocode
```text
START
Initialize online network and target network
Initialize replay buffer
FOR each step:
    Select action and interact with environment
    Store transition in replay buffer
    Sample random mini-batch
    Calculate target using target network
    Update online network
    Periodically copy online weights to target network
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 12: DQN with Experience Replay and Target Network on custom chain
# Install: pip install torch numpy
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class Chain:
    def reset(self):
        self.s = 0
        return np.array([0.0], dtype=np.float32)
    def step(self, a):
        self.s = min(3, self.s + (1 if a == 1 else 0))
        return np.array([self.s/3], dtype=np.float32), (1.0 if self.s == 3 else -0.02), self.s == 3

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 2))
    def forward(self, x): return self.net(x)

env, online, target = Chain(), Net(), Net()
target.load_state_dict(online.state_dict())
optimizer = optim.Adam(online.parameters(), lr=0.001)
memory = deque(maxlen=5000)
gamma, epsilon, batch_size = 0.95, 0.2, 32

for ep in range(300):
    state = env.reset()
    done = False
    while not done:
        action = random.randrange(2) if random.random() < epsilon else int(online(torch.tensor(state)).argmax().item())
        ns, reward, done = env.step(action)
        memory.append((state, action, reward, ns, done))
        state = ns
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            states = torch.tensor(np.array(states), dtype=torch.float32)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
            actions = torch.tensor(actions)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            dones = torch.tensor(dones, dtype=torch.float32)
            q = online(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                y = rewards + gamma * (1-dones) * target(next_states).max(1).values
            loss = nn.MSELoss()(q, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    if ep % 10 == 0:
        target.load_state_dict(online.state_dict())

print("DQN with replay and target network completed.")
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 12: DQN with Experience Replay and Target Network on CartPole
# Install: pip install gymnasium torch numpy
import gymnasium as gym
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    def forward(self, x): return self.net(x)

env = gym.make("CartPole-v1")
online, target = Net(), Net()
target.load_state_dict(online.state_dict())
optimizer = optim.Adam(online.parameters(), lr=0.001)
memory = deque(maxlen=10000)
gamma, epsilon, batch_size = 0.99, 1.0, 64

for ep in range(200):
    state, info = env.reset()
    done = False
    while not done:
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = int(online(torch.tensor(state, dtype=torch.float32)).argmax())
        ns, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        memory.append((state, action, reward, ns, terminated))
        state = ns
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            states = torch.tensor(np.array(states), dtype=torch.float32)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
            actions = torch.tensor(actions)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            dones = torch.tensor(dones, dtype=torch.float32)
            q = online(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                y = rewards + gamma * (1-dones) * target(next_states).max(1).values
            loss = nn.MSELoss()(q, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    epsilon = max(0.05, epsilon * 0.995)
    if ep % 10 == 0:
        target.load_state_dict(online.state_dict())
    print(f"Episode {ep+1} completed")
env.close()
print("DQN with replay and target network completed.")
```

## Conclusion
DQN was improved using a replay buffer and a separate target network. These techniques reduce training instability and correlation in sampled experiences.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.