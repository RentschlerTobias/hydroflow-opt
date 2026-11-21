# Quadratic benchmark: DE versus RL island controllers

This benchmark compares the plain differential-evolution run (`de`), the
off-policy island meta-controllers (`rl` with SAC and `rl_dqn` with DQN)
and a DE run with a doubled population (`de_double`) on the built-in
`quadratic` case. Every run gets the same evaluation budget per island,
so the comparison shows controller behaviour and overhead rather than a
difference in allocated compute.

The case minimizes `x**2 + y**2` over `[-5, 5]` for both parameters. It
is noise-free, deterministic for a fixed seed and cheap enough to run
without a CFD allocation.

## Setup

```toml
[optimization]
islands = 2
population_size = 5   # 10 for de_double
generations = 11      # 5 for de_double
seed = 42
```

| Run | Policy | Population | Generations | Evaluations per island |
| --- | --- | ---: | ---: | ---: |
| `de` | DE | 5 | 11 | 60 |
| `rl` | SAC | 5 | 11 | 60 |
| `rl_dqn` | DQN | 5 | 11 | 60 |
| `de_double` | DE | 10 | 5 | 60 |

The budget is `population_size * (generations + 1)`: the initial
population plus one evaluation round per completed generation. With two
islands, every run performs 120 evaluations in total. The RL runs use
`batch_size = 2`, `buffer_size = 1000`, `learning_starts = 1`,
`learning_steps = 2`, `reward_window = 1` and `net_arch = [16, 16]`.
All runs use `seed = 42`, the local backend, `available_cpus = 2`,
`concurrent_evaluations = 2`, one MPI rank and one thread per rank.

## Command

```bash
source ~/pe
cd /hkfs/work/workspace/scratch/st_ac136362-ws_hydrostack/repos/hydroflow-opt
~/py312-dtoo/bin/python scripts/rl_benchmark.py \
  --runs de,rl,rl_dqn,de_double \
  --seed 42 \
  --target 0.01 \
  --work-dir /scratch/slurm_tmpdir/job_5256655/opencode/rl-bench-full
```

The target is `0.01`. "Candidates to target" is the total number of
evaluations across both islands at the first generation whose best
champion is at or below the target; `—` means the target was not reached
within the budget.

## Environment

| Component | Version |
| --- | --- |
| Python | 3.12.9 |
| pygmo | 2.20.0 |
| stable-baselines3 | 2.9.2 |
| gymnasium | 1.4.0 |
| torch | 2.15.0+cpu |

The full benchmark took about 52 seconds of wall-clock time. Another CFD
calibration job was running on the same node, so the wall-clock column is
indicative only. The objective and candidate counts are the meaningful
comparison.

## Results

| run | policy | pop | gens | best objective | candidates to target | wall-clock (s) | succeeded/failed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| de | DE | 5 | 11 | 0.0757369 | — | 16.92 | 120/0 |
| rl | SAC | 5 | 11 | 0.00851378 | 100 | 14.10 | 120/0 |
| rl_dqn | DQN | 5 | 11 | 1.96932e-05 | 70 | 10.24 | 120/0 |
| de_double | DE | 10 | 5 | 0.101258 | — | 10.03 | 120/0 |

SAC first passed the target at generation 9, DQN at generation 6. The
plain DE configurations did not reach `0.01` within 60 evaluations per
island; their best champions remained at `0.0757` and `0.101`.

The raw machine-readable record is
`<work-dir>/summary.json` with one entry per run, including the target
generation, wall-clock seconds and evaluation counts.

## Interpretation

This is a mechanism and overhead benchmark, not evidence that RL beats
DE. It exercises the full controller path on a deterministic problem
where every evaluation is exact and nearly free.

- With only 60 evaluations per island, SAC and DQN are strongly
  sample-starved. The controller sees two transitions per generation
  (one per island), and 22 transitions over the whole run. A policy
  cannot learn a generally useful DE schedule from that.
- DE remains the strong baseline. Its mutation and crossover settings
  are fixed at sensible defaults, and on a smooth two-dimensional
  quadratic the main source of progress is simply the DE update itself.
- The single-seed result depends on the initial population. A different
  seed can easily reorder these four rows; the table is a snapshot, not
  a statistical claim.
- The RL controller's overhead is Stable-Baselines3 training and model
  persistence in the parent process. In a real CFD workflow, solver
  time dominates both the controller and these DE updates, so the
  wall-clock differences here should not be extrapolated.
- Mixed islands (`algorithm = "mixed"`) are not part of the MVP. Every
  run uses either pure DE or the RL meta-controller for all islands.

## Reproduction

Run the command above with a fresh work directory, then inspect
`<work-dir>/summary.json` and the per-run artifacts under
`<work-dir>/runs/<name>/run/`. To validate the script without producing
documentation, use `--smoke`; it runs one island with five individuals
and one generation. The work directory must be absent or empty, or the
call must add `--force` to recreate it.
