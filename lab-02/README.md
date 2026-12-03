# Lab 2: Grid World Environment using MDP Concepts

## Aim
To implement a Grid World environment using the basic concepts of an MDP.

## Objectives
- Represent each grid cell as a state.
- Use movement directions as actions.
- Give rewards for reaching the goal and penalties for unwanted moves.

## Theory
Grid World is a small environment represented by rows and columns. Each cell is a state. The agent can move up, down, left or right. A goal cell ends the episode and gives a positive reward. Walls or boundaries prevent invalid movement. Grid World is a useful way to understand states, actions, transitions and rewards.

## Algorithm
1. Create a grid and select a start cell and goal cell.
2. Define the possible movement actions.
3. Check whether a move stays inside the grid.
4. Move the agent and give a reward.
5. Stop when the agent reaches the goal or the step limit is reached.

## Pseudocode
```text
START
Create grid, start and goal
Set agent position = start
REPEAT until goal or step limit:
    Choose an action
    Calculate next cell
    If next cell is valid: move agent
    Give reward
STOP
```

## Code 1: Without an external dataset
This version creates a small environment or example directly in Python. No CSV file is required.

See [`without_dataset.py`](without_dataset.py).

```python
# Lab 2: Grid World without an external dataset
grid = [
    ["S", ".", "."],
    ["#", "#", "."],
    [".", ".", "G"]
]
position = [0, 0]
moves = {"UP": (-1, 0), "DOWN": (1, 0),
         "LEFT": (0, -1), "RIGHT": (0, 1)}
path = [tuple(position)]

for action in ["RIGHT", "RIGHT", "DOWN", "DOWN", "LEFT", "LEFT"]:
    dr, dc = moves[action]
    nr, nc = position[0] + dr, position[1] + dc
    if 0 <= nr < 3 and 0 <= nc < 3 and grid[nr][nc] != "#":
        position = [nr, nc]
    path.append(tuple(position))
    print("Action:", action, "Position:", position)
    if grid[position[0]][position[1]] == "G":
        print("Goal reached!")
        break

print("Path:", path)
```

## Code 2: With a built-in Gymnasium environment
This version uses a ready-made environment from Gymnasium. In Reinforcement Learning, the environment generates experience; it is not a fixed CSV dataset.

See [`with_builtin_environment.py`](with_builtin_environment.py).

```python
# Lab 2: Grid World using Gymnasium FrozenLake
# Install: pip install "gymnasium[toy-text]"
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="ansi")
state, info = env.reset(seed=7)
print(env.render())

for action in [2, 2, 1, 1]:  # RIGHT, RIGHT, DOWN, DOWN
    state, reward, terminated, truncated, info = env.step(action)
    print("State:", state, "Reward:", reward)
    print(env.render())
    if terminated or truncated:
        break
env.close()
```

## Conclusion
A Grid World was implemented as an MDP. The agent moved through grid states using actions and received rewards based on its position.

## Run the code
1. Install dependencies from the repository root: `pip install -r requirements.txt`.
2. Run either script with `python without_dataset.py` or `python with_builtin_environment.py`.
3. Gymnasium toy environments are included through the `toy-text` extra in the requirements file.

Note: Reinforcement Learning training is stochastic. Rewards and learning speed can differ between runs.