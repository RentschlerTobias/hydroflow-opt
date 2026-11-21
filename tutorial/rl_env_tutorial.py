"""Iron.nvim tutorial for ``hydroflow_opt.rl_env``.

Run each ``# %%`` block with ``<leader>Ib`` after ``source ~/pe``.
All blocks are expected to pass.
"""

# %% Block 1 - import the module
import numpy as np

from hydroflow_opt.rl_env import (
    DesignEnv,
    decode_action,
    normalize,
    reward_from_objective,
)

print("import ok")  # expected: import ok


# %% Block 2 - normalize maps into [0, 1]
print(normalize([1.0, 2.0], [0.0, 0.0], [2.0, 4.0]))
# expected: [0.5 0.5]


# %% Block 3 - decode_action maps a normalized action
base = np.array([1.0, 2.0])
low = np.array([0.0, 0.0])
high = np.array([2.0, 4.0])

x = decode_action(np.array([1.0, -1.0]), base, low, high, 0.1)
print(x)  # expected: [1.2 1.6]
print(np.array_equal(base, [1.0, 2.0]))  # expected: True


# %% Block 4 - decode_action clips to the bounds
x = decode_action(np.array([10.0, -10.0]), base, low, high, 0.5)
print(x)  # expected: [2. 0.]


# %% Block 5 - mismatched shapes raise ValueError
try:
    decode_action(np.ones(2), np.ones(3), low, high, 0.1)
except ValueError as exc:
    print(type(exc).__name__)  # expected: ValueError


# %% Block 6 - negative sigma raises ValueError
try:
    decode_action(np.ones(2), base, low, high, -0.1)
except ValueError as exc:
    print(type(exc).__name__)  # expected: ValueError


# %% Block 7 - reward is the relative improvement
print(reward_from_objective(90.0, 100.0))  # expected: 0.1


# %% Block 8 - worse designs get a negative reward
print(reward_from_objective(110.0, 100.0))  # expected: -0.1


# %% Block 9 - failed evaluations are strongly negative
print(reward_from_objective(1.0e12, 100.0))  # expected: -10.0


# %% Block 10 - DesignEnv exposes Box spaces
low = np.array([0.0, 0.0])
high = np.array([2.0, 2.0])
base = np.array([1.0, 1.0])


def evaluate(x):
    return [float(np.sum(np.square(x)))]


env = DesignEnv(
    evaluate=evaluate,
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.1,
)
print(env.action_space.shape)       # expected: (2,)
print(env.observation_space.shape)  # expected: (4,)
print(env.candidates)               # expected: []


# %% Block 11 - reset does not evaluate
calls = []


def counting_evaluate(x):
    calls.append(np.array(x, copy=True))
    return [float(np.sum(np.square(x)))]


env = DesignEnv(
    evaluate=counting_evaluate,
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.1,
)
obs, info = env.reset(seed=0)
print(obs)          # expected: [0.5 0.5 1. 0.]
print(obs.dtype)    # expected: float32
print(info)         # expected: {'parent_index': 0}
print(len(calls))   # expected: 0


# %% Block 12 - step evaluates once and rewards the improvement
calls = []


def counting_evaluate(x):
    calls.append(np.array(x, copy=True))
    return [float(np.sum(np.square(x)))]


env = DesignEnv(
    evaluate=counting_evaluate,
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.1,
)
obs, reward, terminated, truncated, info = env.step(
    np.array([-1.0, -1.0], dtype=np.float32)
)
print(round(reward, 6))        # expected: 0.36
print(terminated, truncated)   # expected: True False
print(len(calls))              # expected: 1
print(np.round(info["x"], 6))  # expected: [0.8 0.8]
print(round(info["f"], 6))     # expected: 1.28
print(len(env.candidates))     # expected: 1


# %% Block 13 - step clips the proposal to the bounds
calls = []


def counting_evaluate(x):
    calls.append(np.array(x, copy=True))
    return [float(np.sum(np.square(x)))]


env = DesignEnv(
    evaluate=counting_evaluate,
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.5,
)
obs, reward, terminated, truncated, info = env.step(
    np.array([10.0, 10.0], dtype=np.float32)
)
print(np.round(info["x"], 6))  # expected: [2. 2.]
print(round(reward, 6))        # expected: -3.0
print(len(calls))              # expected: 1


# %% Block 14 - failed evaluations get the penalty reward
def failing_evaluate(x):
    return [1.0e12]


env = DesignEnv(
    evaluate=failing_evaluate,
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.1,
)
obs, reward, terminated, truncated, info = env.step(
    np.array([0.0, 0.0], dtype=np.float32)
)
print(reward)          # expected: -10.0
print(info["failed"])  # expected: True


# %% Block 15 - Gymnasium check_env
from gymnasium.utils.env_checker import check_env


env = DesignEnv(
    evaluate=lambda x: [float(np.sum(np.square(x)))],
    lb=low,
    ub=high,
    parents=[(base, 2.0)],
    sigma=0.1,
)
check_env(env)
print("check_env ok")  # expected: check_env ok


# %% Block 16 - close is a no-op
print(env.close())  # expected: None


# %% Block 17 - invalid bounds raise ValueError
try:
    DesignEnv(
        evaluate=lambda x: [0.0],
        lb=np.array([1.0, 0.0]),
        ub=np.array([1.0, 2.0]),
        parents=[(np.array([1.0, 1.0]), 0.0)],
    )
except ValueError as exc:
    print(type(exc).__name__)  # expected: ValueError


# %% Block 18 - a parent outside the bounds raises ValueError
try:
    DesignEnv(
        evaluate=lambda x: [0.0],
        lb=np.array([0.0, 0.0]),
        ub=np.array([1.0, 1.0]),
        parents=[(np.array([2.0, 0.5]), 0.0)],
    )
except ValueError as exc:
    print(type(exc).__name__)  # expected: ValueError


# %% Block 19 - reset rotates through all parents
order = []
env = DesignEnv(
    evaluate=lambda x: [float(np.sum(np.square(x)))],
    lb=low,
    ub=high,
    parents=[
        (np.array([0.5, 0.5]), 0.5),
        (np.array([1.0, 1.0]), 2.0),
        (np.array([1.5, 1.5]), 4.5),
    ],
    sigma=0.1,
)
positions = []
for _ in range(3):
    obs, info = env.reset()
    order.append(info["parent_index"])
    positions.append(round(float(obs[-1]), 3))
print(order)      # expected: [0, 1, 2]
print(positions)  # expected: [0.0, 0.375, 1.0]
