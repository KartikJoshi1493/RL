# Reinforcement Learning – Practical Labs 1 to 14

**Easy English notes + Hinglish understanding + algorithms + pseudocode + two Python examples for every lab.**

This repository contains 14 separate Reinforcement Learning practicals. The main page gives a quick overview; each lab folder contains the full write-up and both code versions.

## Two code versions in every lab
- **Without external dataset:** a small custom environment or example created in Python.
- **With built-in environment:** a ready-made Gymnasium environment such as FrozenLake, Blackjack or CartPole.

**Dataset note:** Reinforcement Learning normally learns by interacting with an environment rather than reading a fixed labelled CSV dataset. The built-in environment generates the agent's experience; it is not a CSV dataset.

## Installation
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run a practical from its folder, for example:
```bash
cd labs/lab-01
python without_dataset.py
python with_builtin_environment.py
```

## Labs 1–14

### [Lab 1: Simple Markov Decision Process (MDP)](labs/lab-01/README.md)
**Aim:** To understand and implement a simple Markov Decision Process using Python.
**Simple theory:** A Markov Decision Process is a mathematical model for decision-making. It is represented by (S, A, P, R, gamma). S is the set of states, A is the set of actions, P is the transition probability, R is the reward and gamma is the discount factor. The Markov property means that the next state depends on the current state and action, not on the complete history.
**Conclusion:** The simple MDP was represented using states, actions, transition probabilities and rewards. The agent used these components to make sequential decisions.
**Programs:** [Without dataset](labs/lab-01/without_dataset.py) | [Built-in environment](labs/lab-01/with_builtin_environment.py)

### [Lab 2: Grid World Environment using MDP Concepts](labs/lab-02/README.md)
**Aim:** To implement a Grid World environment using the basic concepts of an MDP.
**Simple theory:** Grid World is a small environment represented by rows and columns. Each cell is a state. The agent can move up, down, left or right. A goal cell ends the episode and gives a positive reward. Walls or boundaries prevent invalid movement. Grid World is a useful way to understand states, actions, transitions and rewards.
**Conclusion:** A Grid World was implemented as an MDP. The agent moved through grid states using actions and received rewards based on its position.
**Programs:** [Without dataset](labs/lab-02/without_dataset.py) | [Built-in environment](labs/lab-02/with_builtin_environment.py)

### [Lab 3: Dynamic Programming – Policy Evaluation](labs/lab-03/README.md)
**Aim:** To implement Policy Evaluation using Dynamic Programming.
**Simple theory:** Policy Evaluation calculates how good each state is when the agent follows a fixed policy. It updates the state-value function until the values become stable. It uses the Bellman expectation equation: V(s) = sum over actions and next states of pi(a|s) P(s'|s,a) [R + gamma V(s')]. Dynamic Programming requires a known environment model.
**Conclusion:** Policy Evaluation estimated the state values for a fixed policy by repeatedly applying the Bellman expectation equation until convergence.
**Programs:** [Without dataset](labs/lab-03/without_dataset.py) | [Built-in environment](labs/lab-03/with_builtin_environment.py)

### [Lab 4: Policy Iteration and Value Iteration](labs/lab-04/README.md)
**Aim:** To implement and compare Policy Iteration and Value Iteration algorithms.
**Simple theory:** Policy Iteration repeatedly evaluates the current policy and improves it by choosing the best action. It stops when the policy no longer changes. Value Iteration directly updates each state value using the maximum expected return over all actions. Both methods use a known model of the environment.
**Conclusion:** Policy Iteration and Value Iteration were implemented. Policy Iteration alternates evaluation and improvement, while Value Iteration directly applies the optimality update.
**Programs:** [Without dataset](labs/lab-04/without_dataset.py) | [Built-in environment](labs/lab-04/with_builtin_environment.py)

### [Lab 5: Monte Carlo Prediction for State-Value Estimation](labs/lab-05/README.md)
**Aim:** To estimate state values using Monte Carlo Prediction.
**Simple theory:** Monte Carlo Prediction estimates a state's value from returns collected in complete episodes. It does not need transition probabilities. The return is G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ... . First-Visit Monte Carlo updates a state using its first occurrence in an episode.
**Conclusion:** Monte Carlo Prediction estimated state values by averaging returns from complete episodes. It learned from experience without requiring a transition model.
**Programs:** [Without dataset](labs/lab-05/without_dataset.py) | [Built-in environment](labs/lab-05/with_builtin_environment.py)

### [Lab 6: Monte Carlo Control using Epsilon-Greedy Policy](labs/lab-06/README.md)
**Aim:** To implement Monte Carlo Control with an Epsilon-Greedy policy.
**Simple theory:** Monte Carlo Control learns action values from complete episodes and improves the policy. Epsilon-Greedy selects a random action with probability epsilon and a best-known action otherwise. Exploration tries new actions; exploitation uses the current best action. Q(s,a) is estimated by averaging returns for a state-action pair.
**Conclusion:** Monte Carlo Control learned action values from complete episodes and used an epsilon-greedy policy to balance exploration and exploitation.
**Programs:** [Without dataset](labs/lab-06/without_dataset.py) | [Built-in environment](labs/lab-06/with_builtin_environment.py)

### [Lab 7: Temporal Difference Learning – TD(0) Prediction](labs/lab-07/README.md)
**Aim:** To implement the TD(0) Prediction algorithm.
**Simple theory:** TD(0) updates a state value after every step. It uses the immediate reward and the current estimate of the next state's value. The update is V(s) = V(s) + alpha [r + gamma V(s') - V(s)]. The expression inside brackets is the TD error. TD learning uses bootstrapping because it learns from another current estimate.
**Conclusion:** TD(0) updated state values after each transition using a one-step target. It did not need to wait for the complete episode.
**Programs:** [Without dataset](labs/lab-07/without_dataset.py) | [Built-in environment](labs/lab-07/with_builtin_environment.py)

### [Lab 8: Comparison of TD(0), TD(lambda) and Monte Carlo](labs/lab-08/README.md)
**Aim:** To implement and compare TD(0), TD(lambda) and Monte Carlo learning.
**Simple theory:** Monte Carlo waits until an episode ends and uses the full sampled return. TD(0) updates after one step using the next state's current value. TD(lambda) uses eligibility traces to assign credit to recently visited states. Lambda controls how quickly the traces decay. TD(lambda) combines information from different step lengths.
**Conclusion:** Monte Carlo, TD(0) and TD(lambda) were compared. Monte Carlo uses complete returns, TD(0) uses one-step bootstrapping, and TD(lambda) uses eligibility traces.
**Programs:** [Without dataset](labs/lab-08/without_dataset.py) | [Built-in environment](labs/lab-08/with_builtin_environment.py)

### [Lab 9: SARSA Algorithm for Reinforcement Learning](labs/lab-09/README.md)
**Aim:** To implement the SARSA algorithm for learning action values.
**Simple theory:** SARSA stands for State, Action, Reward, State, Action. It is an on-policy Temporal Difference control algorithm. It updates Q(s,a) using the next action actually selected by the current policy. Its update is Q(s,a) = Q(s,a) + alpha [r + gamma Q(s',a') - Q(s,a)].
**Conclusion:** SARSA learned action values using the action actually selected by its current policy. It is an on-policy TD control method.
**Programs:** [Without dataset](labs/lab-09/without_dataset.py) | [Built-in environment](labs/lab-09/with_builtin_environment.py)

### [Lab 10: Q-Learning and Comparison with SARSA](labs/lab-10/README.md)
**Aim:** To implement Q-Learning and compare it with SARSA.
**Simple theory:** Q-Learning is an off-policy Temporal Difference control algorithm. It updates the current state-action value using the maximum estimated action value in the next state. Its update is Q(s,a) = Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]. Unlike SARSA, it does not use the next action actually selected by the behaviour policy.
**Conclusion:** Q-Learning learned action values using the maximum next-state Q-value. It is off-policy and was compared with on-policy SARSA.
**Programs:** [Without dataset](labs/lab-10/without_dataset.py) | [Built-in environment](labs/lab-10/with_builtin_environment.py)

### [Lab 11: Deep Q-Network (DQN) using a Neural Network](labs/lab-11/README.md)
**Aim:** To implement a Deep Q-Network using a neural network.
**Simple theory:** A Deep Q-Network combines Q-Learning with a neural network. The network receives a state as input and predicts one Q-value for each possible action. The agent selects actions using an epsilon-greedy strategy. A basic DQN can train an online network using the target r + gamma max Q(s',a'), with no replay buffer or separate target network.
**Conclusion:** A DQN was implemented using a neural network to approximate action values. It can handle larger or continuous state spaces better than a simple Q-table.
**Programs:** [Without dataset](labs/lab-11/without_dataset.py) | [Built-in environment](labs/lab-11/with_builtin_environment.py)

### [Lab 12: Experience Replay and Target Network in DQN](labs/lab-12/README.md)
**Aim:** To improve DQN using Experience Replay and a Target Network.
**Simple theory:** Experience Replay stores transitions (state, action, reward, next state, done) in a replay buffer. The agent samples random mini-batches from this buffer to reduce correlation between consecutive experiences. A Target Network calculates learning targets and is updated periodically from the online network. The target is y = r + gamma(1-done) max Q_target(s',a').
**Conclusion:** DQN was improved using a replay buffer and a separate target network. These techniques reduce training instability and correlation in sampled experiences.
**Programs:** [Without dataset](labs/lab-12/without_dataset.py) | [Built-in environment](labs/lab-12/with_builtin_environment.py)

### [Lab 13: Policy Gradient using the REINFORCE Algorithm](labs/lab-13/README.md)
**Aim:** To implement the REINFORCE Policy Gradient algorithm.
**Simple theory:** REINFORCE is a Monte Carlo Policy Gradient algorithm. Instead of learning action values directly, it learns a stochastic policy that gives probabilities for actions. The agent completes an episode, calculates discounted returns and updates the policy. A common loss is -G_t log pi(a_t|s_t).
**Conclusion:** REINFORCE directly learned a stochastic policy using complete episode returns and policy-gradient updates.
**Programs:** [Without dataset](labs/lab-13/without_dataset.py) | [Built-in environment](labs/lab-13/with_builtin_environment.py)

### [Lab 14: REINFORCE with Baseline for Variance Reduction](labs/lab-14/README.md)
**Aim:** To implement REINFORCE with a baseline to reduce policy-gradient variance.
**Simple theory:** REINFORCE with Baseline uses a Policy Network and a Value Network. The Value Network predicts the expected return from a state and acts as a baseline. Advantage is A_t = G_t - V(s_t). The policy is updated using the advantage, while the value network is trained to predict the return. A baseline can reduce variance without changing the expected policy gradient when it does not depend on the selected action.
**Conclusion:** REINFORCE with Baseline used a Value Network to estimate expected returns. The advantage helped reduce variance in policy-gradient updates.
**Programs:** [Without dataset](labs/lab-14/without_dataset.py) | [Built-in environment](labs/lab-14/with_builtin_environment.py)

## Important formulas

| Topic | Formula / key idea |
|---|---|
| MDP | `(S, A, P, R, gamma)` |
| Discounted return | `G_t = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + ...` |
| Bellman expectation | `V(s) = sum_a pi(a|s) sum_s' P(s'|s,a) [R + gamma V(s')]` |
| TD(0) | `V(s) <- V(s) + alpha [r + gamma V(s') - V(s)]` |
| SARSA | `Q(s,a) <- Q(s,a) + alpha [r + gamma Q(s',a') - Q(s,a)]` |
| Q-Learning | `Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]` |
| DQN target | `y = r + gamma(1-done) max_a' Q_target(s',a')` |
| REINFORCE loss | `L = -G_t log pi(a_t|s_t)` |
| Advantage | `A_t = G_t - V(s_t)` |

## Important viva differences

| Comparison | Difference |
|---|---|
| Policy Evaluation vs Improvement | Evaluation calculates values for a fixed policy; improvement chooses better actions. |
| Policy Iteration vs Value Iteration | Policy Iteration alternates evaluation and improvement; Value Iteration directly uses the maximum action value. |
| Monte Carlo vs TD | Monte Carlo updates after a complete episode; TD updates after each step and bootstraps. |
| TD(0) vs TD(lambda) | TD(0) uses one-step learning; TD(lambda) uses eligibility traces. |
| SARSA vs Q-Learning | SARSA uses the selected next action; Q-Learning uses the maximum next-state Q-value. |
| Q-table vs DQN | A Q-table stores values; DQN approximates values with a neural network. |
| Basic DQN vs improved DQN | Improved DQN adds replay memory and a target network. |
| REINFORCE vs Baseline | Baseline version uses `G_t - V(s_t)` as the advantage to reduce variance. |

## Learning map
1. MDP and Grid World: understand states, actions, transitions and rewards.
2. Dynamic Programming: evaluate and improve policies using a known model.
3. Monte Carlo and TD: learn values from sampled experience.
4. SARSA and Q-Learning: learn action values and control behaviour.
5. DQN: use a neural network to estimate action values.
6. REINFORCE: learn action probabilities directly.
7. REINFORCE with Baseline: use a value estimate to reduce policy-gradient variance.

## Notes
- These examples are educational starting points with compact training runs.
- Reinforcement Learning is stochastic. Exact rewards and convergence speed can vary between runs.
- No code can honestly be guaranteed to have zero errors on every computer. Use the listed dependencies and the run instructions.
- For serious experiments, add fixed seeds, evaluation episodes, logging and hyperparameter tuning.

## License
No formal open-source license is included. Add a license file if you want to define reuse permissions.