# Lab 13: REINFORCE on Gymnasium CartPole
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

env, policy = gym.make("CartPole-v1"), Policy()
optimizer = optim.Adam(policy.parameters(), lr=0.001)
gamma = 0.99

for ep in range(300):
    state, info = env.reset()
    log_probs, rewards = [], []
    while True:
        probs = policy(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, term, trunc, info = env.step(action.item())
        rewards.append(reward)
        if term or trunc: break
    G, returns = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    # Normalize returns for numerically steadier updates
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
    loss = torch.stack([-lp * g for lp, g in zip(log_probs, returns)]).sum()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"Episode {ep+1}, score={len(rewards)}")
env.close()
print("REINFORCE training completed.")
