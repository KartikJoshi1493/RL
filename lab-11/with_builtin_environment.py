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
