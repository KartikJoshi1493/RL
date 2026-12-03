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
