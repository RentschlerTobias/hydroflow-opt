"""Gymnasium environment for learned design-vector proposals."""

from __future__ import annotations

import math
from collections.abc import Callable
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


# The policy proposes one normalized action per design parameter. An
# action is not a physical value: it is a step relative to the current
# base design. `sigma` controls how much of the full parameter range one
# unit of action may cover. We scale the action by `sigma` and by the
# box width, add it to the base design, and clip the result to the
# physical bounds.
#
# Why a delta instead of an absolute design? The policy would otherwise
# have to learn absolute positions in a 30-dimensional space. A delta
# around the base design turns the RL island into a learned local
# search and lets it refine solutions that arrive through migration.
#
# Why scale by the box width? Parameter ranges differ by orders of
# magnitude. A single absolute step size would be huge for one
# parameter and tiny for another; scaling by `ub - lb` makes `sigma`
# meaningful for every dimension.
#
# Steps:
#   1. Convert action, base_x, lb and ub to float arrays.
#   2. Check that all four arrays have the same shape.
#   3. Reject a negative sigma; sigma == 0 means "do not move".
#   4. Compute the box width `ub - lb`.
#   5. Compute the physical step `sigma * action * width`.
#   6. Add the step to the base design.
#   7. Clip componentwise to [lb, ub].
#   8. Return a new array and leave the inputs untouched.
#
# Watch out: do not use in-place operations on base_x. `np.asarray`
# may return the caller's array, so `+=` would silently move the
# champion stored in the population.
#
# Tests: tutorial blocks 3-6.

def decode_action(
    action: Any,
    base_x: Any,
    lb: Any,
    ub: Any,
    sigma: float,
) -> np.ndarray:
    """Map a normalized policy action to a design vector."""

    action_array    = np.asarray(action, dtype=float)
    base_x_array    = np.asarray(base_x, dtype=float)
    lb_array        = np.asarray(lb, dtype=float)
    ub_array        = np.asarray(ub, dtype=float)

    if not (
        action_array.shape
        == base_x_array.shape
        == lb_array.shape
        == ub_array.shape
    ):
        raise ValueError(
            "action, base, lower/upper bound (lb,ub) must have the same shape"
        )

    if sigma < 0:
        raise ValueError("sigma must be non-negative")

    width = ub_array - lb_array
    delta = sigma * action_array * width

    proposed_design = np.clip(
        base_x_array + delta,
        a_min=lb_array,
        a_max=ub_array,
    )
    return proposed_design


# The environment must turn an objective value into a bounded scalar
# reward. Absolute objective values can be huge, negative, or on
# different scales, so we use the relative improvement over the base
# design:
#
#   raw = (fitness_base - fitness_new)
#         / max(|fitness_base|, 1e-12)
#
# A positive value means the proposal is better, because we minimize.
#
# Steps:
#   1. Treat non-finite values and values at or above half the penalty
#      as failed evaluations and return -reward_clip immediately, so
#      nan cannot propagate into the replay buffer.
#   2. Build a positive denominator from |fitness_base|. The 1e-12
#      guard prevents division by zero when the base objective is 0.
#   3. Compute the relative improvement.
#   4. Clip to [-reward_clip, reward_clip]. The 1e12 penalty and a
#      single lucky sample must not dominate the value function.
#   5. Return a Python float, as Gymnasium and SB3 expect.
#
# Why not use -fitness_new directly? The critic would have to learn the
# objective scale, and a constant offset would dominate the Q-values
# without changing the ranking.
#
# Tests: tutorial blocks 7-9.
# __________________________________________________________________

def reward_from_objective(

    fitness_new: float,
    fitness_base: float,
    penalty: float = PENALTY,
    reward_clip: float = REWARD_CLIP,
) -> float:
    """Convert an objective value into a bounded reward."""

    if not math.isfinite(fitness_new) or fitness_new >= penalty / 2:
        return -reward_clip

    denom = max(abs(fitness_base), 1e-12)
    reward_raw = (fitness_base - fitness_new) / denom
    reward = np.clip(reward_raw, -reward_clip, reward_clip)

    return float(reward)


# A one-step contextual bandit around the current champion. Each
# episode proposes exactly one design, evaluates it once, and returns
# the relative improvement as reward. There is no hidden state and no
# temporal credit assignment, which keeps the RL side small and makes
# each generation independent.
#
# The environment deliberately knows nothing about pygmo: `evaluate`
# is any callable that returns a sequence with the objective at index
# 0. In the UDA it will be `pop.problem.fitness`.
# __________________________________________________________________


class DesignEnv(Env):
    """One-step environment that proposes designs around a champion."""

    # Build the spaces and validate the inputs once. Failing fast here is
    # important: a wrong bound, a champion outside the box, or a bad
    # reference scale would otherwise surface only after an expensive CFD
    # evaluation.
    #
    # Steps:
    #   1. Keep `evaluate` and convert lb, ub and base_x to float arrays.
    #   2. Require lb, ub and base_x to have the same 1-D shape.
    #   3. Require every lower bound to be smaller than its upper bound.
    #   4. Require the champion to lie inside [lb, ub].
    #   5. Require sigma > 0. sigma == 0 is allowed in decode_action,
    #      but an environment with no step would never explore.
    #   6. Use f_ref = max(abs(base_f), 1.0) when no reference is given.
    #      It scales the fitness term in the observation.
    #   7. Create Box spaces: action in [-1, 1]^n, observation in
    #      [-1, 1]^(n + 1).
    #   8. Create an empty `candidates` list. The UDA reads it after the
    #      episode to merge the proposals into the population.
    #   9. Set render_mode and call super().__init__().
    #
    # Tests: tutorial blocks 10, 17, 18.
    def __init__(
        self,
        evaluate: Callable[[np.ndarray], Any],
        lb: Any,
        ub: Any,
        base_x: Any,
        base_f: float,
        sigma: float = MUTATION_SCALE,
        f_ref: float | None = None,
        reward_clip: float = REWARD_CLIP,
        penalty: float = PENALTY,
    ) -> None:
        """Create the environment from bounds, a champion, and a callable."""

        super().__init__()

        lb_array = np.array(lb, dtype=float)
        ub_array = np.array(ub, dtype=float)
        base_x_array = np.array(base_x, dtype=float)

        if lb_array.ndim != 1:
            raise ValueError("lb and ub must be one-dimensional")

        if ub_array.shape != lb_array.shape:
            raise ValueError("lb and ub must have the same shape")

        if base_x_array.shape != lb_array.shape:
            raise ValueError("base_x must have the same shape as lb and ub")

        if not (
            np.all(np.isfinite(lb_array))
            and np.all(np.isfinite(ub_array))
            and np.all(np.isfinite(base_x_array))
        ):
            raise ValueError("bounds and base_x must be finite")

        if np.any(lb_array >= ub_array):
            raise ValueError(
                "each lower bound must be smaller than its upper bound"
            )

        outside = (base_x_array < lb_array) | (base_x_array > ub_array)
        if np.any(outside):
            raise ValueError("base_x must lie inside [lb, ub]")

        sigma = float(sigma)
        if sigma <= 0:
            raise ValueError("sigma must be positive")

        base_f = float(base_f)
        if not math.isfinite(base_f):
            raise ValueError("base_f must be finite")

        if f_ref is None:
            f_ref = max(abs(base_f), 1.0)

        f_ref = float(f_ref)
        if not math.isfinite(f_ref) or f_ref <= 0:
            raise ValueError("f_ref must be positive and finite")

        self.evaluate = evaluate
        self.lb = lb_array
        self.ub = ub_array
        self.base_x = base_x_array
        self.base_f = base_f
        self.sigma = sigma
        self.f_ref = f_ref
        self.reward_clip = float(reward_clip)
        self.penalty = float(penalty)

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
            shape=(size + 1,),
            dtype=np.float32,
        )

        self.candidates: list[tuple[np.ndarray, list[float]]] = []
        self.render_mode = None

    # The policy sees a normalized version of the design and a scaled
    # fitness value. Normalization is not cosmetic: the TiStoS parameters
    # range from 0.005 to 1.3, so raw values would give the network a
    # badly conditioned input.
    #
    # Steps:
    #   1. Normalize x with (x - lb) / (ub - lb); the result is in [0, 1].
    #   2. Scale the objective by f_ref and clip it to [-1, 1].
    #   3. Concatenate both parts and cast to float32, matching the
    #      observation_space dtype.
    #
    # The fitness term tells the policy how good the current champion is,
    # while the reward remains a relative improvement. Keeping both makes
    # the value function easier to learn.
    #
    # Tests: tutorial blocks 11-14.
    def _observation(self, x: Any, f: float) -> np.ndarray:
        """Build the normalized observation vector."""
        x_array = np.asarray(x, dtype=float)

        if x_array.shape != self.lb.shape:
            raise ValueError("x must have the same shape as lb and ub")

        design_part = normalize(x_array, self.lb, self.ub)

        if not math.isfinite(f):
            fitness_part = -1.0
        else:
            fitness_part = float(np.clip(f / self.f_ref, -1.0, 1.0))

        return np.concatenate(
            [design_part, np.array([fitness_part], dtype=float)]
        ).astype(np.float32)

    # A new episode starts at the current champion. `reset` must not
    # call `evaluate`: the champion was already evaluated when it entered
    # the population, and an extra call would break the
    # one-evaluation-per-step accounting in the UDA.
    #
    # Steps:
    #   1. If a seed is given, forward it to super().reset(seed=seed) so
    #      Gymnasium can seed the action space.
    #   2. Return the normalized champion observation and an empty info
    #      dict.
    #
    # Tests: tutorial block 11.
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the champion observation without evaluating."""
        if seed is not None:
            super().reset(seed=seed)

        return self._observation(self.base_x, self.base_f), {}

    # One episode step: decode the action, evaluate exactly one design,
    # and turn the objective into a reward. The UDA relies on the
    # one-evaluation-per-call invariant: it must match population_size
    # fitness calls per island and generation.
    #
    # Steps:
    #   1. Rebuild the unclipped proposal `raw` with the same formula as
    #      decode_action. This is needed to report whether clipping
    #      happened; keep the operation order identical to avoid
    #      spurious float differences.
    #   2. Decode the action to a valid design x.
    #   3. Evaluate x exactly once and read the objective at index 0.
    #   4. Append (x, [fitness]) to `candidates`; this is the pygmo
    #      fitness format the UDA merges later.
    #   5. Compute the reward from the relative improvement.
    #   6. Return the observation of x, terminated=True, truncated=False,
    #      and an info dict with x, fitness, failed, clipped and
    #      clipped_fraction.
    #   7. Do not change base_x or base_f; the next generation gets a
    #      new environment with the next champion.
    #
    # `clipped` and `clipped_fraction` are diagnostics, not learning
    # signals. SB3 ignores info. Watch them over generations: if many
    # proposals hit the bounds, sigma is too large.
    #
    # Tests: tutorial blocks 12-14.
    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Propose one design, evaluate it, and return the reward."""

        width = self.ub - self.lb
        action_array = np.asarray(action, dtype=float)

        raw = self.base_x + self.sigma * action_array * width

        x = decode_action(
            action_array,
            self.base_x,
            self.lb,
            self.ub,
            self.sigma,
        )

        f = float(self.evaluate(x)[0])
        self.candidates.append((x, [f]))

        reward = reward_from_objective(
            f,
            self.base_f,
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

    # The environment owns no external resources. Kept explicit so the
    # Gymnasium contract is visible.
    def close(self) -> None:
        """Release resources; this environment has none."""
        return None
