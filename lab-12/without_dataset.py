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
