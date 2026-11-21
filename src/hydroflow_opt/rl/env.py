"""Action presets and the Gymnasium interface for island control.

The island meta-controller chooses how the *next* differential-
evolution (DE) generation of one island should be run. It does not
propose design vectors itself; it selects a mutation strength, a
crossover rate and a DE variant. The actual design work stays inside
pygmo and the existing island machinery.

This module is deliberately tiny. The controller is trained from a
replay buffer in the parent process, so no on-policy Gymnasium rollout
happens here. The environment exists for two reasons:

* SB3 needs a Gymnasium space to infer the action and observation
  shapes when a policy is built.
* tests and students can inspect, reset and step the interface without
  starting an optimizer.

Why an explicit action preset table? DQN can only choose a finite set
of actions. The eight presets cover the common trade-offs between
exploration (large F), exploitation (small F), fast convergence
(best/1) and robustness (rand/2). They are also a useful debugging
baseline for the continuous policies: if SAC/TD3 cannot beat a fixed
preset, the controller is not learning anything useful.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# A compact summary of one island is enough for a first meta-controller:
# best, mean and spread of the fitness, diversity, stagnation and time.
OBSERVATION_SIZE = 6

# Rewards are clipped so that one very good or very bad generation
# cannot dominate the critic. The runner and this package must agree on
# this value because the reward is computed outside the environment.
REWARD_CLIP = 10.0

try:
    from gymnasium import Env, spaces
except ImportError as exc:  # pragma: no cover - depends on the extra
    raise RuntimeError(
        "RL support requires the optional 'rl' extra: "
        "pip install 'hydroflow-opt[rl]'"
    ) from exc


@dataclass(frozen=True)
class DEAction:
    """One complete DE configuration for a single generation.

    The fields map directly onto pygmo's DE constructor. Keeping them
    in a small frozen value object makes actions easy to compare, log
    and send to another process.

    Attributes:
        label: Human-readable preset name, used in logs.
        f: Differential weight F in [0, 1].
        cr: Crossover rate CR in [0, 1].
        variant: pygmo DE variant in [1, 10].
    """

    label: str
    f: float
    cr: float
    variant: int

    def __post_init__(self) -> None:
        """Reject values that pygmo would reject or silently normalize.

        Why fail here? A bad action that reaches the optimizer burns a
        whole generation of expensive evaluations. Catching it at the
        controller boundary keeps the failure cheap and local.
        """
        if not math.isfinite(float(self.f)):
            raise ValueError("f must be finite")
        if not math.isfinite(float(self.cr)):
            raise ValueError("cr must be finite")
        if not 0.0 <= float(self.f) <= 1.0:
            raise ValueError("f must be in [0, 1]")
        if not 0.0 <= float(self.cr) <= 1.0:
            raise ValueError("cr must be in [0, 1]")
        if not 1 <= int(self.variant) <= 10:
            raise ValueError("variant must be in [1, 10]")


ACTION_PRESETS: tuple[DEAction, ...] = (
    DEAction("rand/1/exp F=0.5 CR=0.9", 0.5, 0.9, 2),
    DEAction("rand/1/exp F=0.7 CR=0.9", 0.7, 0.9, 2),
    DEAction("rand/1/exp F=0.9 CR=0.9", 0.9, 0.9, 2),
    DEAction("rand/1/bin F=0.5 CR=0.5", 0.5, 0.5, 7),
    DEAction("rand/1/bin F=0.7 CR=0.7", 0.7, 0.7, 7),
    DEAction("best/1/bin F=0.5 CR=0.9", 0.5, 0.9, 6),
    DEAction("rand-to-best/1/bin F=0.8 CR=0.3", 0.8, 0.3, 8),
    DEAction("rand/2/bin F=0.6 CR=1.0", 0.6, 1.0, 10),
)


def decode_continuous_action(action: Sequence[float]) -> DEAction:
    """Map a normalized SAC/TD3 action to a concrete DE configuration.

    SAC and TD3 emit continuous values in [-1, 1]. We decode the first
    two components linearly onto F and CR. The third component picks a
    DE variant. Keeping the network output bounded makes the policy
    independent of the physical parameter ranges of a case.

    DQN cannot emit a continuous vector, so it selects one of the eight
    entries in ACTION_PRESETS instead. The continuous path is the same
    action space with a coarse variant quantization; rounding the
    variant is intentional because pygmo only accepts integers.

    Steps:
      1. Convert the action to a float array and require shape (3,).
      2. Require all components to be finite; nan must not reach pygmo.
      3. Map a[0] and a[1] from [-1, 1] to [0, 1] and clip.
      4. Map a[2] from [-1, 1] to a variant index in [1, 10] and clip.
      5. Return a DEAction with a descriptive label.

    Args:
        action: Policy output with three components in [-1, 1].

    Returns:
        The decoded DE configuration.
    """
    values = np.asarray(action, dtype=float)
    if values.shape != (3,):
        raise ValueError("continuous action must have shape (3,)")
    if not np.all(np.isfinite(values)):
        raise ValueError("continuous action must be finite")

    f = float(np.clip((values[0] + 1.0) / 2.0, 0.0, 1.0))
    cr = float(np.clip((values[1] + 1.0) / 2.0, 0.0, 1.0))
    variant = int(
        np.clip(round((values[2] + 1.0) / 2.0 * 9.0) + 1, 1, 10)
    )

    label = f"continuous F={f:.3f} CR={cr:.3f} variant={variant}"
    return DEAction(label=label, f=f, cr=cr, variant=variant)


def _as_observation(value: Any) -> np.ndarray:
    """Validate and clip a controller observation to shape (6,).

    The observation is produced by ``build_observation`` in
    ``islands.py``. Tests and resume code may hand us a stored vector,
    so validate it here instead of trusting the caller. Clipping keeps
    a slightly out-of-range float from breaking the Box space; nan is
    rejected because it would poison the replay buffer.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (OBSERVATION_SIZE,):
        raise ValueError(
            f"observation must have shape ({OBSERVATION_SIZE},)"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("observation must be finite")
    return np.clip(array, -1.0, 1.0).astype(np.float32)


class IslandControlEnv(Env):
    """Gymnasium interface for one island meta-controller step.

    One step means "pick the DE settings for the next generation". The
    real reward is the island's fitness progress, which is only known
    after that generation has run. The runner therefore computes the
    reward and writes the transition directly into the controller's
    replay buffer; this environment never drives a rollout.

    Why keep an environment at all? SB3 builds the policy from
    ``action_space`` and ``observation_space``. Using a real Gymnasium
    object avoids hard-coding network shapes in the controller and
    gives students a familiar interface to inspect.

    Attributes:
        action_mode: Either ``"continuous"`` for SAC/TD3 or
            ``"discrete"`` for DQN.
    """

    def __init__(self, action_mode: str = "continuous") -> None:
        """Create the observation and action spaces.

        Steps:
          1. Reject an unknown action mode.
          2. Create a Box observation space with six values in [-1, 1].
          3. Create a continuous Box action space of three values, or a
             Discrete space with one entry per action preset.
          4. Keep ``render_mode`` unset; the controller is headless.

        Args:
            action_mode: ``"continuous"`` or ``"discrete"``.
        """
        super().__init__()
        if action_mode not in {"continuous", "discrete"}:
            raise ValueError(
                "action_mode must be 'continuous' or 'discrete'"
            )

        self.action_mode = action_mode
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )
        if action_mode == "continuous":
            self.action_space: spaces.Space[Any] = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(3,),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(len(ACTION_PRESETS))

        self.render_mode = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the initial observation for a controller step.

        By default the controller starts from a neutral zero vector. The
        runner overrides it with ``options["observation"]`` because the
        real state comes from the island checkpoint, not from a
        synthetic reset. A reset never evaluates the case.

        Steps:
          1. If a seed is given, forward it to the base environment.
          2. If ``options`` contains an observation, validate and clip
             it to shape (6,).
          3. Otherwise return a zero vector.
          4. Return an empty info dict.

        Args:
            seed: Optional Gymnasium seed.
            options: Optional dict; ``{"observation": array}`` overrides
                the zero observation.

        Returns:
            The observation and an empty info dictionary.
        """
        if seed is not None:
            super().reset(seed=seed)

        if options is not None and "observation" in options:
            observation = _as_observation(options["observation"])
        else:
            observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)

        return observation, {}

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Accept one meta-action without running an optimizer.

        A one-step episode is always terminated. The reward is zero
        here on purpose: the runner knows the old and new island fitness
        and computes the real reward with
        ``islands.progress_reward``. Returning a fake reward would make
        the replay buffer depend on where the transition was built.

        Steps:
          1. Return a zero next observation.
          2. Return reward 0.0, terminated=True, truncated=False.
          3. Echo the action in the info dict for logging and tests.

        Args:
            action: A continuous vector or a preset index.

        Returns:
            ``(observation, 0.0, True, False, {"action": action})``.
        """
        observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        return observation, 0.0, True, False, {"action": action}

    def close(self) -> None:
        """Release resources.

        The environment holds only numpy spaces, so there is nothing to
        close. The method exists because Gymnasium callers expect it and
        because a future version may own a renderer.
        """
