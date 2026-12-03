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
