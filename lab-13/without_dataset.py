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
