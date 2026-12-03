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
