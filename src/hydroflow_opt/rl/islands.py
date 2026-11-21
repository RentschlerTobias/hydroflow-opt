"""Pure helpers for reading and rewarding one island checkpoint.

An island checkpoint is the small dictionary the runner already writes
for every island::

    {"x": [[...], ...], "f": [[f], ...]}

The functions in this module turn that dictionary into observations
and rewards for the meta-controller. They are intentionally pure: no
pygmo, no Gymnasium, no global state. That makes them cheap to test and
safe to call from the parent process before any worker is started.

Why keep this separate from ``env.py``? ``env.py`` needs Gymnasium and
SB3, which are optional dependencies. The statistics and reward rules
must also work in a process that only resumes a run and never builds a
policy, so they stay dependency-free numpy code.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

# Kept in sync with ``env.REWARD_CLIP``. Importing that module would
# require Gymnasium, and these helpers must also work without the
# optional 'rl' extra.
REWARD_CLIP = 10.0

# Accept a tiny overshoot from a checkpoint that was written in float32
# or serialized through JSON. Anything larger is a real bug.
_BOUND_TOLERANCE = 1.0e-9

# Pairwise distances are quadratic. Above this many individuals the
# exact value buys nothing that the policy can use, so we subsample.
_MAX_DIVERSITY_ROWS = 128


def _state_arrays(
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an island state and return its vectors and fitnesses.

    A malformed checkpoint must fail loudly. Silently dropping a bad
    row would make the observation describe a different population
    than the one the runner actually evolves.

    Steps:
      1. Read ``x`` and ``f`` and convert them to float arrays.
      2. Reject an empty state.
      3. Require ``x`` to be a 2-D matrix of finite values.
      4. Accept ``f`` as ``(n,)`` or ``(n, 1)`` and require as many
         rows as ``x``.
      5. Require the objective column to be finite.
    """
    if not isinstance(state, dict):
        raise TypeError("island state must be a dictionary")
    try:
        x_raw = state["x"]
        f_raw = state["f"]
    except KeyError as exc:
        raise ValueError(
            "island state must contain 'x' and 'f'"
        ) from exc

    vectors = np.asarray(x_raw, dtype=float)
    fitness = np.asarray(f_raw, dtype=float)

    if vectors.size == 0 or fitness.size == 0:
        raise ValueError("island state must contain at least one individual")

    if vectors.ndim != 2:
        raise ValueError("state['x'] must be a two-dimensional array")

    if fitness.ndim == 1:
        fitness = fitness.reshape(-1, 1)
    if fitness.ndim != 2 or fitness.shape[1] < 1:
        raise ValueError("state['f'] must have one row per individual")

    if vectors.shape[0] != fitness.shape[0]:
        raise ValueError("state['x'] and state['f'] must have equal length")

    if not np.all(np.isfinite(vectors)):
        raise ValueError("state['x'] must be finite")

    objective = fitness[:, 0]
    if not np.all(np.isfinite(objective)):
        raise ValueError("state['f'] must be finite")

    return vectors, fitness


def island_best(state: dict[str, Any]) -> float:
    """Return the best objective value of one island.

    The optimizer minimizes, so the best value is the minimum of the
    first fitness column.

    Steps:
      1. Validate the state and extract the objective column.
      2. Return the minimum as a Python float.

    Args:
        state: Island checkpoint with ``x`` and ``f``.

    Returns:
        The smallest finite objective value.
    """
    _, fitness = _state_arrays(state)
    return float(np.min(fitness[:, 0]))


def island_fitness_stats(
    state: dict[str, Any],
) -> tuple[float, float, float]:
    """Return best, mean and population standard deviation.

    The observation needs a robust summary, not a full fitness
    histogram. ``ddof=0`` is deliberate: the island is the complete
    population, not a sample from a larger one.

    Steps:
      1. Validate the state and extract the objective column.
      2. Compute the minimum, arithmetic mean and population std.
      3. Return three Python floats.

    Args:
        state: Island checkpoint with ``x`` and ``f``.

    Returns:
        ``(best, mean, std)``.
    """
    _, fitness = _state_arrays(state)
    values = fitness[:, 0]
    return (
        float(np.min(values)),
        float(np.mean(values)),
        float(np.std(values, ddof=0)),
    )


def normalized_diversity(
    vectors: Any,
    lower_bounds: Any,
    upper_bounds: Any,
) -> float:
    """Measure population spread inside the normalized design box.

    Raw Euclidean distance is meaningless when parameters have very
    different units. Normalizing every coordinate to [0, 1] first makes
    one unit of distance comparable across dimensions. Dividing by
    ``sqrt(dim)`` maps the diagonal to 1, so the result is a fraction
    that the policy can consume directly.

    Steps:
      1. Convert vectors and bounds to float arrays and validate their
         shapes.
      2. Require finite vectors inside [lb, ub], allowing a tiny
         serialization tolerance.
      3. Return 0.0 for fewer than two vectors: one point has no
         diversity.
      4. Deterministically subsample at most 128 evenly spaced rows
         when the island is large.
      5. Normalize, compute all pairwise Euclidean distances and take
         their mean.
      6. Divide by ``sqrt(dim)`` and clip to [0, 1].

    Args:
        vectors: Array of shape ``(n, dim)``.
        lower_bounds: Lower box bounds of length ``dim``.
        upper_bounds: Upper box bounds of length ``dim``.

    Returns:
        Mean normalized pairwise distance in [0, 1].
    """
    points = np.asarray(vectors, dtype=float)
    lb = np.asarray(lower_bounds, dtype=float)
    ub = np.asarray(upper_bounds, dtype=float)

    if lb.ndim != 1 or ub.shape != lb.shape:
        raise ValueError("lower and upper bounds must be one-dimensional")
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("bounds must be finite")
    if np.any(lb >= ub):
        raise ValueError(
            "each lower bound must be smaller than its upper bound"
        )
    if points.ndim != 2 or points.shape[1] != lb.size:
        raise ValueError("vectors must have shape (n, len(lower_bounds))")
    if not np.all(np.isfinite(points)):
        raise ValueError("vectors must be finite")

    tolerance = _BOUND_TOLERANCE * np.maximum(
        1.0, np.maximum(np.abs(lb), np.abs(ub))
    )
    below = points < lb - tolerance
    above = points > ub + tolerance
    if np.any(below) or np.any(above):
        raise ValueError("vectors must lie inside [lower, upper]")

    if points.shape[0] < 2:
        return 0.0

    if points.shape[0] > _MAX_DIVERSITY_ROWS:
        indices = np.linspace(
            0,
            points.shape[0] - 1,
            num=_MAX_DIVERSITY_ROWS,
            dtype=int,
        )
        points = points[indices]

    unit = (points - lb) / (ub - lb)
    differences = unit[:, None, :] - unit[None, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=-1))
    pairwise = distances[np.triu_indices(unit.shape[0], k=1)]
    diversity = float(np.mean(pairwise) / math.sqrt(unit.shape[1]))

    return float(np.clip(diversity, 0.0, 1.0))


def stagnation_update(
    previous_best: float,
    new_best: float,
    counter: int,
    tolerance: float | None = None,
) -> int:
    """Update the number of generations without real progress.

    A strict ``new_best < previous_best`` is too fragile for floating
    point objectives: a change in the last bit would reset the counter
    forever. The default tolerance scales with the objective, so it
    works for values around -4e5 as well as for values around 1.

    Steps:
      1. Require finite objective values and a non-negative counter.
      2. Use ``1e-12 * max(1, |previous_best|)`` when no tolerance is
         given.
      3. Reset to 0 on a meaningful improvement.
      4. Otherwise return ``counter + 1``.

    Args:
        previous_best: Best value before the generation.
        new_best: Best value after the generation.
        counter: Current stagnation counter.
        tolerance: Optional absolute improvement threshold.

    Returns:
        The updated counter.
    """
    if not math.isfinite(float(previous_best)):
        raise ValueError("previous_best must be finite")
    if not math.isfinite(float(new_best)):
        raise ValueError("new_best must be finite")
    if isinstance(counter, bool) or int(counter) < 0:
        raise ValueError("counter must be a non-negative integer")
    counter = int(counter)

    if tolerance is None:
        tolerance = 1.0e-12 * max(1.0, abs(float(previous_best)))
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")

    if float(new_best) < float(previous_best) - tolerance:
        return 0
    return counter + 1


def progress_reward(
    previous_best: float,
    new_best: float,
    penalty: float = 1.0e12,
    reward_clip: float = REWARD_CLIP,
) -> float:
    """Turn the island's fitness progress into a bounded reward.

    The literal improvement ratio ``log(previous / new)`` is wrong for
    the objectives used by our cases. TiStoS objectives are negative
    (around -4e5), so the ratio is positive but the logarithm is
    undefined or has the wrong sign depending on which value is larger.
    A relative difference is sign-robust::

        rel = (previous_best - new_best)
              / max(|previous_best|, |new_best|, 1e-12)

    ``rel`` is positive when the island improved because the optimizer
    minimizes. ``log1p`` compresses large improvements without changing
    the sign.

    Steps:
      1. Treat non-finite values and penalty values as failed
         generations and return ``-reward_clip``.
      2. Build a positive scale from both objectives.
      3. Compute the signed relative improvement.
      4. Apply ``sign(rel) * log1p(|rel|)``.
      5. Clip to ``[-reward_clip, reward_clip]`` and return a float.

    Args:
        previous_best: Best finite objective before the generation.
        new_best: Best objective after the generation.
        penalty: Objective value used for failed evaluations.
        reward_clip: Symmetric reward bound.

    Returns:
        A reward in ``[-reward_clip, reward_clip]``.
    """
    previous = float(previous_best)
    current = float(new_best)

    if (
        not math.isfinite(previous)
        or not math.isfinite(current)
        or previous >= penalty / 2.0
        or current >= penalty / 2.0
    ):
        return -float(reward_clip)

    scale = max(abs(previous), abs(current), 1.0e-12)
    relative = (previous - current) / scale
    magnitude = math.log1p(abs(relative))
    reward = math.copysign(magnitude, relative) if relative else 0.0

    return float(np.clip(reward, -reward_clip, reward_clip))


def relative_advantage(
    raw_rewards: Any,
    reward_clip: float = REWARD_CLIP,
) -> list[float]:
    """Center rewards against a shared baseline.

    Islands may have objectives on different scales. Centering each
    batch against the mean reward of the batch removes the common
    offset and lets one policy compare "this generation was good"
    across islands. The baseline is zero for a single reward because
    centering one value would always produce zero and destroy the only
    learning signal.

    Steps:
      1. Convert the rewards to a list and reject non-finite values
         later, not here; a failed evaluation is a valid -clip reward.
      2. Use baseline 0.0 for fewer than two rewards or when no reward
         is finite.
      3. Otherwise use the mean of the finite rewards.
      4. Return ``clip(raw - baseline)``; map non-finite raw values to
         ``-reward_clip``.

    Args:
        raw_rewards: Sequence of uncentered rewards.
        reward_clip: Symmetric reward bound.

    Returns:
        A list with one centered reward per input value.
    """
    values = [float(value) for value in raw_rewards]
    finite = [value for value in values if math.isfinite(value)]

    baseline = (
        0.0
        if len(values) < 2 or not finite
        else float(np.mean(finite))
    )

    result: list[float] = []
    for value in values:
        if not math.isfinite(value):
            result.append(-float(reward_clip))
        else:
            result.append(
                float(np.clip(value - baseline, -reward_clip, reward_clip))
            )
    return result


def _best_objective_lenient(state: dict[str, Any]) -> float:
    """Return an island's best objective without rejecting nan rows.

    ``island_best`` is strict because an observation built from a
    non-finite population is meaningless. ``fitness_scale`` has a
    different job: it only needs a scale, and a failed evaluation must
    not prevent the remaining islands from contributing one. This
    helper therefore ignores non-finite rows and returns nan when no
    finite objective remains.

    Steps:
      1. Validate the presence and shape of ``state["f"]``.
      2. Select the objective column.
      3. Drop non-finite values.
      4. Return the minimum, or nan for an all-nan island.
    """
    if not isinstance(state, dict) or "f" not in state:
        raise ValueError("island state must contain 'f'")

    fitness = np.asarray(state["f"], dtype=float)
    if fitness.size == 0:
        raise ValueError("island state must contain at least one individual")
    if fitness.ndim == 1:
        fitness = fitness.reshape(-1, 1)
    if fitness.ndim != 2 or fitness.shape[1] < 1:
        raise ValueError("state['f'] must have one row per individual")

    column = fitness[:, 0]
    finite = column[np.isfinite(column)]
    if finite.size == 0:
        return math.nan
    return float(np.min(finite))


def fitness_scale(
    states: Any,
    penalty: float = 1.0e12,
) -> float:
    """Return a positive scale for normalizing objective values.

    The observation stores fitness relative to a scale, not in physical
    units. A scale below 1.0 would amplify a tiny objective into the
    full [-1, 1] range and make noise look important, so the result is
    at least 1.0. Penalty values are ignored; they carry no ranking
    information.

    Steps:
      1. Compute the best value of every state, ignoring non-finite
         rows inside a single island.
      2. Drop non-finite values and values at or above half the
         penalty.
      3. Return 1.0 when nothing usable remains.
      4. Otherwise return ``max(1.0, max(|best|))``.

    Args:
        states: Iterable of island checkpoints.
        penalty: Objective value used for failed evaluations.

    Returns:
        A scale of at least 1.0.
    """
    bests: list[float] = []
    for state in states:
        bests.append(_best_objective_lenient(state))

    usable = [
        abs(value)
        for value in bests
        if math.isfinite(value) and value < penalty / 2.0
    ]
    if not usable:
        return 1.0
    return float(max(1.0, max(usable)))


def build_observation(
    state: dict[str, Any],
    *,
    previous_best: float,
    stagnation: int,
    generation: int,
    horizon: int,
    scale: float,
    lower_bounds: Any,
    upper_bounds: Any,
) -> np.ndarray:
    """Build the six-value observation consumed by the controller.

    The vector combines absolute quality, population spread, progress
    and time. Each term is clipped to its own range so a single extreme
    island cannot saturate the whole input.

    Layout::

        [best, mean, std, diversity, stagnation, generation]

    Steps:
      1. Validate the scale, horizon, generation and counter.
      2. Compute best, mean and population std of the island.
      3. Measure normalized diversity in the design box.
      4. Normalize the three fitness terms by ``scale``.
      5. Normalize stagnation by the horizon.
      6. Normalize time by ``horizon - 1``.
      7. Assemble a float32 vector and verify it is finite and inside
         [-1, 1].

    Args:
        state: Island checkpoint with ``x`` and ``f``.
        previous_best: Best value before the current generation. Kept
            in the signature so the caller documents the transition
            even though the current statistics already contain it.
        stagnation: Generations since the last improvement.
        generation: One-based generation number.
        horizon: Planned number of generations.
        scale: Positive fitness scale from ``fitness_scale``.
        lower_bounds: Lower design bounds.
        upper_bounds: Upper design bounds.

    Returns:
        A float32 array of length ``OBSERVATION_SIZE`` (6).
    """
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be positive and finite")
    if int(horizon) < 1:
        raise ValueError("horizon must be at least one")
    if int(generation) < 0:
        raise ValueError("generation must be non-negative")
    if int(stagnation) < 0:
        raise ValueError("stagnation must be non-negative")
    if not math.isfinite(float(previous_best)):
        raise ValueError("previous_best must be finite")

    best, mean, std = island_fitness_stats(state)
    vectors, _ = _state_arrays(state)
    diversity = normalized_diversity(
        vectors,
        lower_bounds,
        upper_bounds,
    )

    best_norm = float(np.clip(best / scale, -1.0, 1.0))
    mean_norm = float(np.clip(mean / scale, -1.0, 1.0))
    std_norm = float(np.clip(std / scale, 0.0, 1.0))
    stagnation_norm = float(
        np.clip(stagnation / max(1, int(horizon)), 0.0, 1.0)
    )
    time_norm = float(
        np.clip(
            (int(generation) - 1) / max(1, int(horizon) - 1),
            0.0,
            1.0,
        )
    )

    observation = np.array(
        [
            best_norm,
            mean_norm,
            std_norm,
            diversity,
            stagnation_norm,
            time_norm,
        ],
        dtype=np.float32,
    )

    if not np.all(np.isfinite(observation)):
        raise ValueError("observation contains non-finite values")
    if np.any(observation < -1.0) or np.any(observation > 1.0):
        raise ValueError("observation must lie inside [-1, 1]")

    return observation


def copy_elite(
    source_state: dict[str, Any],
    target_state: dict[str, Any],
) -> dict[str, Any]:
    """Copy the source champion over the target's worst individual.

    This helper is reserved for a future island-migration extension. The
    MVP runner still uses pygmo's built-in migration and does not call
    it. Keeping the rule here, next to the statistics, makes the
    intended semantics testable before the runner changes.

    Steps:
      1. Validate both states and require the same design dimension.
      2. Find the source champion and the target's worst individual.
      3. Deep-copy the target so the caller's state is never mutated.
      4. If the champion is strictly better, overwrite only the worst
         vector and its objective.
      5. Return the copy.

    Args:
        source_state: Island that donates its champion.
        target_state: Island that may receive the champion.

    Returns:
        A new target state; the inputs are unchanged.
    """
    source_vectors, source_fitness = _state_arrays(source_state)
    target_vectors, target_fitness = _state_arrays(target_state)

    if source_vectors.shape[1] != target_vectors.shape[1]:
        raise ValueError(
            "source and target islands must have the same dimension"
        )

    champion = int(np.argmin(source_fitness[:, 0]))
    worst = int(np.argmax(target_fitness[:, 0]))
    champion_value = float(source_fitness[champion, 0])
    worst_value = float(target_fitness[worst, 0])

    result = copy.deepcopy(target_state)
    if champion_value >= worst_value:
        return result

    result["x"] = [list(row) for row in target_vectors]
    result["f"] = [
        [float(value)] for value in target_fitness[:, 0]
    ]
    result["x"][worst] = [
        float(value) for value in source_vectors[champion]
    ]
    result["f"][worst] = [champion_value]
    return result
