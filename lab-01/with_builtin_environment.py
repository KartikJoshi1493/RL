# Lab 1: Inspect a built-in MDP environment
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=False)
P = env.unwrapped.P

print("Number of states:", env.observation_space.n)
print("Number of actions:", env.action_space.n)
print("Transitions from state 0:")
for action, outcomes in P[0].items():
    print("Action", action, "->", outcomes)

env.close()
