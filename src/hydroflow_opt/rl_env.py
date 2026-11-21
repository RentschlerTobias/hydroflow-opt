"""Gymnasium environment for learned design-vector proposals."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from gymnasium import Env, spaces

PENALTY = 1.0e12
REWARD_CLIP = 10.0
MUTATION_SCALE = 0.1


def normalize(x: Any, lb: Any, ub: Any) -> np.ndarray:
    """Normalize a design vector into the unit box."""
    x_array = np.asarray(x, dtype=float)
    lb_array = np.asarray(lb, dtype=float)
    ub_array = np.asarray(ub, dtype=float)
    return (x_array - lb_array) / (ub_array - lb_array)


def decode_action(
    action: Any,
    parent_x: Any,
    lb: Any,
    ub: Any,
    sigma: float,
) -> np.ndarray:
    """Map a normalized policy action to a design vector.

    An action is not a physical value: it is a step relative to one
    parent design. `sigma` controls how much of the full parameter range
    one unit of action may cover. We scale the action by `sigma` and by
    the box width, add it to the parent design, and clip the result to
    the physical bounds.

    Why a delta instead of an absolute design? The policy would
    otherwise have to learn absolute positions in a 30-dimensional
    space. A delta around the parent turns the RL island into a learned
    local search and lets it refine solutions that arrive through
    migration.

    Why scale by the box width? Parameter ranges differ by orders of
    magnitude. A single absolute step size would be huge for one
    parameter and tiny for another; scaling by `ub - lb` makes `sigma`
    meaningful for every dimension.

    Steps:
      1. Convert action, parent_x, lb and ub to float arrays.
      2. Check that all four arrays have the same shape.
      3. Reject a negative sigma; sigma == 0 means "do not move".
      4. Compute the box width `ub - lb`.
      5. Compute the physical step `sigma * action * width`.
      6. Add the step to the parent design.
      7. Clip componentwise to [lb, ub].
      8. Return a new array and leave the inputs untouched.

    Do not use in-place operations on parent_x. `np.asarray` may return
    the caller's array, so `+=` would silently move an individual stored
    in the population.
    """

    action_array = np.asarray(action, dtype=float)
    parent_x_array = np.asarray(parent_x, dtype=float)
    lb_array = np.asarray(lb, dtype=float)
    ub_array = np.asarray(ub, dtype=float)

    if not (
        action_array.shape
        == parent_x_array.shape
        == lb_array.shape
        == ub_array.shape
    ):
        raise ValueError(
            "action, parent_x, lb and ub must have the same shape"
        )

    if sigma < 0:
        raise ValueError("sigma must be non-negative")

    width = ub_array - lb_array
    delta = sigma * action_array * width

    proposed_design = np.clip(
        parent_x_array + delta,
        a_min=lb_array,
        a_max=ub_array,
    )
    return proposed_design


def reward_from_objective(
    fitness_new: float,
    fitness_parent: float,
    penalty: float = PENALTY,
    reward_clip: float = REWARD_CLIP,
) -> float:
    """Convert an objective value into a bounded reward.

    Absolute objective values can be huge, negative, or on different
    scales, so we use the relative improvement over the parent design:

        raw = (fitness_parent - fitness_new)
              / max(|fitness_parent|, 1e-12)

    A positive value means the proposal is better, because we minimize.

    Steps:
      1. Treat non-finite values and values at or above half the
         penalty as failed evaluations and return -reward_clip
         immediately, so nan cannot propagate into the replay buffer.
      2. Build a positive denominator from |fitness_parent|. The 1e-12
         guard prevents division by zero when the parent objective is 0.
      3. Compute the relative improvement.
      4. Clip to [-reward_clip, reward_clip]. The 1e12 penalty and a
         single lucky sample must not dominate the value function.
      5. Return a Python float, as Gymnasium and SB3 expect.

    Why not use -fitness_new directly? The critic would have to learn
    the objective scale, and a constant offset would dominate the
    Q-values without changing the ranking.
    """

    if not math.isfinite(fitness_new) or fitness_new >= penalty / 2:
        return -reward_clip

    denom = max(abs(fitness_parent), 1e-12)
    reward_raw = (fitness_parent - fitness_new) / denom
    reward = np.clip(reward_raw, -reward_clip, reward_clip)

    return float(reward)


def _validate_parents(
    parents: Sequence[tuple[Any, float]],
    lb: np.ndarray,
    ub: np.ndarray,
) -> list[tuple[np.ndarray, float]]:
    """Validate the evaluated parents and normalize them to arrays."""
    values = list(parents)
    if not values:
        raise ValueError("parents must contain at least one individual")

    checked: list[tuple[np.ndarray, float]] = []
    for index, (vector, fitness) in enumerate(values):
        x = np.array(vector, dtype=float)
        if x.shape != lb.shape:
            raise ValueError(
                f"parents[{index}] must have the same shape as lb and ub"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError(f"parents[{index}] must be finite")
        outside = (x < lb) | (x > ub)
        if np.any(outside):
            raise ValueError(f"parents[{index}] must lie inside [lb, ub]")
        value = float(fitness)
        if not math.isfinite(value):
            raise ValueError(f"parents[{index}] fitness must be finite")
        checked.append((x, value))
    return checked


class DesignEnv(Env):
    """One-step environment that proposes designs around a parent.

    Each episode takes one already evaluated individual as its parent,
    proposes exactly one design, evaluates it once, and returns the
    relative improvement as reward. There is no hidden state and no
    temporal credit assignment.

    Parents are used in order and wrap around, so len(parents) episodes
    cover every individual of the island exactly once. The UDA relies on
    that: one generation means one episode per individual.

    Why not a single best individual? Proposals around one point collapse
    into a local search. Rotating over the whole population keeps the
    island diverse and gives the policy many contexts to learn from.

    The environment deliberately knows nothing about pygmo: `evaluate`
    is any callable that returns a sequence with the objective at index
    0. In the UDA it will be `pop.problem.fitness`.
    """

    def __init__(
        self,
        evaluate: Callable[[np.ndarray], Any],
        lb: Any,
        ub: Any,
        parents: Sequence[tuple[Any, float]],
        sigma: float = MUTATION_SCALE,
        f_ref: float | None = None,
        reward_clip: float = REWARD_CLIP,
        penalty: float = PENALTY,
    ) -> None:
        """Create the environment from bounds, parents, and a callable.

        Failing fast here is important: a wrong bound, a parent outside
        the box, or a bad reference scale would otherwise surface only
        after an expensive CFD evaluation.

        Steps:
          1. Keep `evaluate` and convert lb and ub to float arrays.
          2. Require one-dimensional bounds with lb < ub everywhere.
          3. Convert every parent to (float vector, finite fitness) and
             require the vector to match the bounds and lie inside them.
          4. Require at least one parent; otherwise reset() has nothing
             to select.
          5. Require sigma > 0. sigma == 0 is allowed in decode_action,
             but an environment with no step would never explore.
          6. Use f_ref = max(|f| over all parents, 1.0) when no
             reference is given. It scales the absolute fitness term in
             the observation.
          7. Take f_best and f_worst from the parents. Their difference
             places a parent between the best and the worst individual.
          8. Start with parents[0] as the current parent and an index of
             zero.
          9. Create Box spaces: action in [-1, 1]^n, observation in
             [-1, 1]^(n + 2).
         10. Create an empty `candidates` list. The UDA reads it after
             the episodes to build the next generation.
        """

        super().__init__()

        lb_array = np.array(lb, dtype=float)
        ub_array = np.array(ub, dtype=float)

        if lb_array.ndim != 1:
            raise ValueError("lb and ub must be one-dimensional")

        if ub_array.shape != lb_array.shape:
            raise ValueError("lb and ub must have the same shape")

        if not (
            np.all(np.isfinite(lb_array))
            and np.all(np.isfinite(ub_array))
        ):
            raise ValueError("bounds must be finite")

        if np.any(lb_array >= ub_array):
            raise ValueError(
                "each lower bound must be smaller than its upper bound"
            )

        sigma = float(sigma)
        if sigma <= 0:
            raise ValueError("sigma must be positive")

        checked_parents = _validate_parents(parents, lb_array, ub_array)
        fitness_values = [value for _, value in checked_parents]
        f_best = min(fitness_values)
        f_worst = max(fitness_values)

        if f_ref is None:
            f_ref = max(
                max(abs(value) for _, value in checked_parents),
                1.0,
            )

        f_ref = float(f_ref)
        if not math.isfinite(f_ref) or f_ref <= 0:
            raise ValueError("f_ref must be positive and finite")

        self.evaluate = evaluate
        self.lb = lb_array
        self.ub = ub_array
        self.parents = checked_parents
        self.f_best = f_best
        self.f_worst = f_worst
        # self._f_spread = max(f_worst - f_best, 1e-12)
        self._f_spread = max(
            f_worst - f_best,
            1e-6 * max(abs(f_best), 1.0),
            1e-12,
        )
        self.sigma = sigma
        self.f_ref = f_ref
        self.penalty = float(penalty)
        self.reward_clip = float(reward_clip)
        self._next_parent = 0
        self.parent_x, self.parent_f = checked_parents[0]
        self.current_parent = 0

        size = lb_array.size
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(size,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(size + 2,),
            dtype=np.float32,
        )

        self.candidates: list[tuple[np.ndarray, list[float]]] = []
        self.parent_indices: list[int] = []
        self.render_mode = None

    def _observation(self, x: Any, f: float) -> np.ndarray:
        """Build the normalized observation vector.

        Normalization is not cosmetic: the TiStoS parameters range from
        0.005 to 1.3, so raw values would give the network a badly
        conditioned input.

        Steps:
          1. Normalize x with (x - lb) / (ub - lb); the result is in
             [0, 1].
          2. Scale the objective by f_ref and clip it to [-1, 1]. This
             is the absolute quality, comparable across generations.
          3. Place the value between the parents' best and worst:
             (f - f_best) / max(f_worst - f_best, 1e-12), clipped to
             [0, 1]. 0 means best, 1 means worst. This is the relative
             quality inside the current population.
          4. Concatenate the three parts and cast to float32, matching
             the observation_space dtype.

        Why both fitness terms? The absolute one answers "how good is
        this island overall", the relative one answers "where does this
        parent sit inside it". Without the second, the policy cannot
        tell the best individual of a weak population from the worst
        individual of a strong one.

        A non-finite objective is a failed evaluation: it gets the
        lowest absolute fitness and the worst relative position, so the
        policy learns to move away from such regions.
        """
        x_array = np.asarray(x, dtype=float)

        if x_array.shape != self.lb.shape:
            raise ValueError("x must have the same shape as lb and ub")

        design_part = normalize(x_array, self.lb, self.ub)

        if not math.isfinite(f):
            fitness_part = -1.0
            position_part = 1.0
        else:
            fitness_part = float(np.clip(f / self.f_ref, -1.0, 1.0))
            position_part = float(
                np.clip((f - self.f_best) / self._f_spread, 0.0, 1.0)
            )

        return np.concatenate(
            [
                design_part,
                np.array([fitness_part, position_part], dtype=float),
            ]
        ).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Select the next parent and return its observation.

        Parents are used in order and wrap around, so len(parents)
        resets cover every individual exactly once. A reset never
        evaluates: the parent was already evaluated when it entered the
        population, and an extra call would break the
        one-evaluation-per-step accounting in the UDA.

        Steps:
          1. If a seed is given, forward it to super().reset(seed=seed)
             and restart the cycle at parents[0], so seeded resets are
             reproducible.
          2. Take parents[self._next_parent], advance the index modulo
             len(parents), and store it as the current parent.
          3. Return its observation and the parent index in info.
        """
        if seed is not None:
            super().reset(seed=seed)
            self._next_parent = 0

        index = self._next_parent
        self._next_parent = (index + 1) % len(self.parents)
        self.parent_x, self.parent_f = self.parents[index]
        self.current_parent = index

        return self._observation(self.parent_x, self.parent_f), {
            "parent_index": index
        }

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Propose one design, evaluate it, and return the reward.

        The UDA relies on the one-evaluation-per-call invariant: this
        method must produce exactly one fitness call.

        Steps:
          1. Rebuild the unclipped proposal `raw` with the same formula
             as decode_action. This is needed to report whether clipping
             happened; keep the operation order identical to avoid
             spurious float differences.
          2. Decode the action to a valid design x.
          3. Evaluate x exactly once and read the objective at index 0.
          4. Append (x, [fitness]) to `candidates` and the index of the
             parent that produced it to `parent_indices`. The tuple is
             the pygmo fitness format the UDA uses later.
          5. Compute the reward from the relative improvement over the
             current parent.
          6. Return the observation of x, terminated=True,
             truncated=False, and an info dict with x, fitness, failed,
             clipped and clipped_fraction.
          7. Do not change the current parent; the next reset selects
             the next individual.

        `clipped` and `clipped_fraction` are diagnostics, not learning
        signals. SB3 ignores info. Watch them over generations: if many
        proposals hit the bounds, sigma is too large.
        """

        width = self.ub - self.lb
        action_array = np.asarray(action, dtype=float)

        raw = self.parent_x + self.sigma * action_array * width

        x = decode_action(
            action_array,
            self.parent_x,
            self.lb,
            self.ub,
            self.sigma,
        )

        f = float(self.evaluate(x)[0])
        self.candidates.append((x, [f]))
        self.parent_indices.append(self.current_parent)

        reward = reward_from_objective(
            f,
            self.parent_f,
            penalty=self.penalty,
            reward_clip=self.reward_clip,
        )

        info = {
            "x": x,
            "f": f,
            "failed": not math.isfinite(f)
            or f >= self.penalty / 2,
            "clipped": bool(np.any(raw != x)),
            "clipped_fraction": float(np.mean(raw != x)),
        }

        return (
            self._observation(x, f),
            reward,
            True,
            False,
            info,
        )

    def close(self) -> None:
        """Release resources; this environment has none.

        Kept explicit so the Gymnasium contract is visible.
        """
        return None
