# Optimization

`hydroflow-opt` provides single-objective optimization through pygmo. By default it runs differential evolution (DE); an optional off-policy reinforcement-learning (RL) meta-controller can choose the DE settings for each island and generation. A plugin supplies the ordered parameter names and physical bounds; pygmo supplies vectors within those bounds.

## Islands and concurrency

Each island has its own population and performs one differential-evolution generation at a time. Islands use pygmo multiprocessing and exchange migrants through a fully connected topology.

```text
optimization.islands ≤ resources.concurrent_evaluations
```

Candidate identifiers record their origin, for example:

```text
island-002-initial-004
island-002-generation-000003-trial-004
```

A failed evaluation receives an internal penalty objective of `1e12`, while its persisted result remains marked as failed.

## RL island meta-controller

`optimization.algorithm` selects the population update. Only these values
are supported:

- `"de"` (default): pygmo differential evolution with the configured
  `differential_weight` and `crossover_rate`.
- `"rl"`: an off-policy SB3 controller chooses `(F, CR, variant)` for every
  island and generation, then pygmo still performs the DE update.

`"mixed"` (some DE islands and some RL islands in one run) is deliberately
rejected in the MVP. It needs a per-island algorithm selector, a different
checkpoint schema and a migration rule between dissimilar populations.

RL support is optional:

```bash
pip install 'hydroflow-opt[rl]'
```

Without that extra, `algorithm = "de"` runs unchanged and
`algorithm = "rl"` fails early with an actionable error.

### Why off-policy

Each island produces exactly **one transition per generation**: one
observation, one action, one reward. CFD evaluations are expensive, so
throwing that transition away after a single update would waste most of
the budget. SAC, TD3 and DQN are off-policy and keep a replay buffer, which
lets them reuse every transition for many gradient steps. PPO and A2C are
on-policy and are intentionally not supported. Every transition is a
one-step episode (`done = True`) because the action only affects the next
generation and there is no later state to bootstrap from.

### Configuration

```toml
[optimization]
islands = 2
population_size = 5
generations = 20
seed = 42
algorithm = "rl"

[optimization.rl]
policy = "SAC"
net_arch = [64, 64]
batch_size = 32
buffer_size = 100000
learning_starts = 8
learning_steps = 32
reward_window = 2
replay_buffer = true
device = "cpu"
train = true
```

| Field | Default | Meaning |
|---|---|---|
| `policy` | `"SAC"` | Learner. Accepts `SAC`, `TD3` or `DQN` case-insensitively and stores the uppercase name. |
| `learning_rate` | `3.0e-4` | Optimizer step size. |
| `batch_size` | `32` | Transitions per gradient step. |
| `buffer_size` | `100000` | Replay-buffer capacity in transitions; must be at least `batch_size`. |
| `learning_starts` | `8` | Transitions required before the first update. |
| `learning_steps` | `32` | Gradient steps per controller training call. |
| `reward_window` | `2` | Train the controller every N generations. |
| `net_arch` | `[64, 64]` | Hidden layer widths of the MLP. |
| `replay_buffer` | `true` | Persist and restore the replay buffer next to the policy. |
| `device` | `"cpu"` | Torch device, for example `"cpu"` or `"cuda:0"`. |
| `train` | `true` | Set to `false` to evaluate a frozen policy without gradient updates. |
| `model_file` | unset | Optional policy checkpoint path. Relative paths are resolved against the TOML file's directory; the run's own checkpoint remains authoritative. |

`optimization.population_size` must remain at least five because pygmo DE
requires it, even for an RL run. A small runnable configuration is
`examples/rl_quadratic.toml`.

### Actions

SAC and TD3 use a continuous three-value action in `[-1, 1]`:

- the first value maps linearly to the DE mutation weight `F` in `[0, 1]`,
- the second maps to the crossover rate `CR` in `[0, 1]`,
- the third is quantized to a pygmo DE variant in `[1, 10]`.

DQN uses a discrete action space and selects one of the eight presets in
`hydroflow_opt.rl.env.ACTION_PRESETS`. The presets cover exploration-heavy
`rand/1/exp`, balanced `rand/1/bin`, fast `best/1/bin`, `rand-to-best/1/bin`
and the broader `rand/2/bin` configuration.

### Observation

The controller sees six normalized values:

```text
[best_norm, mean_norm, std_norm, diversity, stagnation/k, t/k]
```

- `best_norm`, `mean_norm` and `std_norm` are the island's best, mean and
  population standard deviation divided by a shared fitness scale and
  clipped to `[-1, 1]`.
- `diversity` is the mean pairwise Euclidean distance of the population in
  the normalized design box, divided by `sqrt(dimension)`.
- `stagnation/k` counts generations without meaningful improvement,
  normalized by the horizon `k = optimization.generations`.
- `t/k` is the normalized generation index `(generation - 1) / (k - 1)`.

### Reward

The raw reward is a sign-robust logarithmic improvement:

```text
rel    = (previous_best - new_best) / max(|previous_best|, |new_best|, 1e-12)
reward = sign(rel) * log1p(|rel|)
```

A plain `log(previous/new)` ratio is wrong for the negative objectives used
by many cases (TiStoS objectives are around `-4e5`). The relative form keeps
the correct sign, and clipping bounds a single lucky or failed generation.
Rewards are centered across islands with a relative advantage before they
enter the replay buffer. `reward_window` controls how often `learn()` runs;
recording still happens after every generation.

### Persistence and resume

An RL run writes its controller state under the run directory:

```text
optimization/rl/policy.zip
optimization/rl/policy-buffer.pkl
optimization/rl/actions.json
```

`checkpoint.json` also contains an `rl` block with the policy id, relative
model and buffer paths, weights hash, buffer size, per-island best values,
stagnation counters, action log and nested RNG counters. Resume loads the
policy and replay buffer, restores the counters and continues from the last
completed generation. If the policy file is missing, the controller warns
and starts a fresh model instead of aborting the run; a missing replay
buffer is recreated empty. Deleting only the `rl` block is also
recoverable: the state is rebuilt from the island populations.

### Determinism

Actions and training use seeds derived from the run seed, island and
generation through `_derived_seed`. SAC RNG state is saved and restored
around sampling, TD3 exploration noise is seeded, and the controller limits
torch to one thread (`torch.set_num_threads(1)`) so results do not depend on
thread scheduling. Reproducibility is best-effort across different SB3,
torch or CPU versions.

## Checkpoints and resume

A new optimization requires an empty run directory. Hydroflow-opt writes a checkpoint after each island initialization and completed generation. Resume uses the stored effective configuration rather than the original TOML file:

```bash
hydroflow-opt resume path/to/run
```

The manifest records Python, platform, backend, core, pygmo, NumPy, and plugin versions. Version changes on resume produce warnings. Reproducibility is best-effort because solver and platform behavior may still differ.

## Initial populations
By default, initial populations are generated and evaluated concurrently across islands, using the same process pool as evolution. This is an explicit hydroflow-opt initialization step: population construction already runs fitness evaluations, so it is dispatched to workers before evolution begins. Candidates within each island are evaluated sequentially, with overall concurrency limited by `optimization.islands` and `resources.concurrent_evaluations`.

`initial_population_file` can provide previously evaluated designs. It is a JSON object whose values are `[parameter_vector, objective]` records:

```json
{
  "design-17": [[0.2, -0.4], 0.2],
  "design-42": [[0.1, 0.3], 0.1]
}
```

The file must contain at least `population_size` finite, in-bounds records. Each island samples independently using its derived seed. The file is copied into the run directory so resume does not depend on the original location.
