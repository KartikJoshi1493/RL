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
