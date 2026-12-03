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
