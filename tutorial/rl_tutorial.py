"""Iron.nvim tutorial for hydroflow_opt.rl.

Run each ``# %%`` block with <leader>Ib after ``source ~/pe``.
All blocks are expected to pass.
"""

# %% Block 1 - imports and spec
import tempfile
from pathlib import Path

import numpy as np
import pygmo as pg

from hydroflow_opt.rl import RLProposalUDA, RLSpec
from hydroflow_opt.rl.proposal import (
    _collect_proposals,
    _load_or_create_model,
    _model_paths,
    _new_model,
    _replace_offspring,
    _save_model,
)
from hydroflow_opt.rl_env import DesignEnv

spec = RLSpec(
    algo="sac",
    batch_size=2,
    buffer_size=100,
    learning_starts=1,
    net_arch=(8, 8),
    device="cpu",
)
print(spec.algo)      # expected: sac
print(spec.net_arch)  # expected: (8, 8)

# %% Block 2 - test problem and environment
CALLS = []


class Quadratic:
    def fitness(self, x):
        CALLS.append(np.array(x, copy=True))
        return [float(np.sum(np.square(x)))]

    def get_bounds(self):
        return ([0.0, 0.0], [2.0, 2.0])


problem = pg.problem(Quadratic())
pop = pg.population(problem, 2, seed=0)
CALLS.clear()

lb, ub = problem.get_bounds()
parents = list(zip(pop.get_x(), pop.get_f()[:, 0]))
env = DesignEnv(
    evaluate=problem.fitness,
    lb=lb,
    ub=ub,
    parents=parents,
    sigma=spec.step_scale,
)
print(pop.get_x().shape)            # expected: (2, 2)
print(env.observation_space.shape)  # expected: (3,)

# %% Block 3 - _new_model
model = _new_model(spec, env, seed=0)
print(type(model).__name__)      # expected: SAC
print(model.action_space.shape)  # expected: (2,)
print(model.num_timesteps)       # expected: 0

# %% Block 4 - save and load
tmp = Path(tempfile.mkdtemp(prefix="hydroflow-rl-"))
model_path, buffer_path = _model_paths(tmp, island=0)

_save_model(model, model_path, buffer_path, save_buffer=True)
print(model_path.exists())   # expected: True
print(buffer_path.exists())  # expected: True

loaded = _load_or_create_model(
    spec,
    env,
    model_path,
    buffer_path,
    seed=0,
)
print(type(loaded).__name__)  # expected: SAC
print(loaded.num_timesteps)   # expected: 0

# %% Block 5 - one-to-one replacement
old = pg.population(problem, 0)
old.push_back([1.0, 1.0], [2.0])
old.push_back([1.5, 1.5], [4.5])

candidates = [
    (np.array([0.1, 0.1]), [0.02]),
    (np.array([1.9, 1.9]), [7.22]),
]
new_pop = _replace_offspring(old, candidates, [0, 1])
print(len(new_pop))                          # expected: 2
print(new_pop.get_x().tolist())
# expected: [[0.1, 0.1], [1.5, 1.5]]
print(np.round(new_pop.get_f().ravel(), 2))  # expected: [0.02 4.5]

# Dieselben Vorschlaege, aber vertauschte Eltern
swapped = _replace_offspring(old, candidates, [1, 0])
print(np.round(swapped.get_f().ravel(), 2))  # expected: [2.   0.02]

# %% Block 6 - collect proposals without training
env2 = DesignEnv(
    evaluate=problem.fitness,
    lb=lb,
    ub=ub,
    parents=parents,
    sigma=spec.step_scale,
)
CALLS.clear()
proposals = _collect_proposals(model, env2, count=2)
print(len(proposals))  # expected: 2
print(len(CALLS))      # expected: 2

# %% Block 7 - UDA metadata
uda = RLProposalUDA(
    spec=spec,
    model_path=model_path,
    buffer_path=buffer_path,
    island=0,
    seed=0,
)
print(uda.get_name())             # expected: RL proposal (sac)
print(uda.get_state()["algo"])    # expected: sac
print(uda.get_state()["island"])  # expected: 0

# %% Block 8 - one generation through the UDA
pop2 = pg.population(problem, 2, seed=1)
CALLS.clear()
new_pop = uda.evolve(pop2)
print(len(new_pop))         # expected: 2
print(len(CALLS))           # expected: 2
print(model_path.exists())  # expected: True

# %% Block 9 - the model continues from the saved state
CALLS.clear()
new_pop2 = uda.evolve(new_pop)
print(len(new_pop2))  # expected: 2
print(len(CALLS))     # expected: 2

loaded2 = _load_or_create_model(
    spec,
    env,
    model_path,
    buffer_path,
    seed=0,
)
print(loaded2.num_timesteps)  # expected: 4

# %% Block 10 - evaluation-only mode
spec_eval = RLSpec(
    algo="sac",
    batch_size=2,
    buffer_size=100,
    learning_starts=1,
    net_arch=(8, 8),
    device="cpu",
    train=False,
)
model_path_eval, _ = _model_paths(tmp, island=1)
uda_eval = RLProposalUDA(
    spec=spec_eval,
    model_path=model_path_eval,
    buffer_path=None,
    island=1,
    seed=0,
)
pop3 = pg.population(problem, 2, seed=2)
CALLS.clear()
new_pop3 = uda_eval.evolve(pop3)
print(len(new_pop3))  # expected: 2
print(len(CALLS))     # expected: 2
