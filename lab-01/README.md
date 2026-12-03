# Lab 1: Simple Markov Decision Process (MDP)

## Aim
To understand and implement a simple Markov Decision Process using Python.

## Objectives
- Identify states, actions, rewards and transition probabilities.
- Understand how an agent moves from one state to another.
- Calculate the expected value of an action.

## Theory
A Markov Decision Process is a mathematical model for decision-making. It is represented by (S, A, P, R, gamma). S is the set of states, A is the set of actions, P is the transition probability, R is the reward and gamma is the discount factor. The Markov property means that the next state depends on the current state and action, not on the complete history.

## Algorithm
1. Define the states and available actions.
2. Define transition probabilities and rewards.
3. Choose a starting state.
4. Select an action and sample the next state using its transition probabilities.
5. Receive the reward and continue until a terminal state is reached.

## Pseudocode
```text
START
Define states, actions, transitions and rewards
Set current state
WHILE current state is not terminal:
    Select an action
    Find next state using transition probabilities
    Receive reward
    Set current state = next state
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 1: Simple MDP without an external dataset
import random

states = ["Start", "Middle", "Goal"]
actions = ["go"]
transitions = {
    ("Start", "go"): [("Middle", 1.0, -1)],
    ("Middle", "go"): [("Goal", 1.0, 10)]
}
gamma = 0.9

state = "Start"
total_reward = 0
while state != "Goal":
    action = random.choice(actions)
    choices = transitions[(state, action)]
    next_state, probability, reward = random.choices(
        choices, weights=[x[1] for x in choices]
    )[0]
    print(f"{state} --{action}--> {next_state}, reward={reward}")
    total_reward += reward
    state = next_state

print("Episode reward:", total_reward)
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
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
```

## Conclusion
The simple MDP was represented using states, actions, transition probabilities and rewards. The agent used these components to make sequential decisions.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.