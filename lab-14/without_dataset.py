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
