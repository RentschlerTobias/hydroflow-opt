"""Off-policy meta-controller for one optimization island.

The controller chooses the DE configuration for the next generation of
an island. It lives in the parent process and is never pickled into a
``pg.mp_island`` worker: a torch model and a replay buffer are far too
large and too fragile for pygmo's per-call serialization. Only the
resulting action (three floats or one preset index) crosses the process
boundary.

Why off-policy? Every generation produces exactly one transition per
island, and generations are expensive. On-policy methods would have to
throw the policy away after every update. SAC, TD3 and DQN keep a
replay buffer and can learn from thousands of past generations, which
is the only way a meta-controller can see enough data in a normal run.

Why ``done=True`` for every transition? The meta-controller is a
one-step bandit: the action changes the next generation, and the
resulting reward has no further temporal dependence inside the same
episode. Each transition is therefore a complete episode of length
one. SB3's off-policy algorithms only use ``done`` to mask bootstrapping
in the target value; ``True`` correctly says "do not bootstrap".

Why does DQN use a private epsilon schedule? SB3's exploration schedule
is tied to ``learn()`` calls and global timesteps. The runner may not
call ``learn()`` every generation, and it needs reproducible actions
from a seed. A small seeded epsilon-greedy rule in ``act`` gives both
properties without relying on SB3's internal counters.

Why seed torch around SAC's ``predict``? ``deterministic=False`` samples
from the policy distribution using the global torch RNG. Without
save/restore, one island's sampling would change the next island's
action and make tests or replays irreproducible. The restore makes
``predict`` a pure function of the observation and the seed.
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hydroflow_opt.rl.env import (
    ACTION_PRESETS,
    OBSERVATION_SIZE,
    IslandControlEnv,
)


@dataclass(frozen=True)
class ControllerConfig:
    """Hyperparameters for the island meta-controller.

    The defaults target a tiny MLP on CPU. ``learning_starts`` is much
    smaller than in the per-design policy because an island produces
    only one transition per generation; waiting for hundreds of
    transitions would mean waiting for hundreds of CFD campaigns.

    Attributes:
        policy: One of ``"SAC"``, ``"TD3"`` or ``"DQN"``.
        learning_rate: Optimizer learning rate.
        batch_size: Minibatch size for one gradient step.
        buffer_size: Replay-buffer capacity in transitions.
        learning_starts: Transitions needed before the first update.
        learning_steps: Gradient steps per ``learn`` call.
        reward_window: Generations used by the runner's reward window.
        net_arch: Hidden layer sizes for the MLP.
        replay_buffer: Whether to persist the replay buffer.
        device: Torch device string.
        train: Whether ``learn`` may update the policy.
        model_file: Optional run-relative checkpoint path override.
    """

    policy: str = "SAC"
    learning_rate: float = 3.0e-4
    batch_size: int = 32
    buffer_size: int = 100_000
    learning_starts: int = 8
    learning_steps: int = 32
    reward_window: int = 2
    net_arch: tuple[int, ...] = (64, 64)
    replay_buffer: bool = True
    device: str = "cpu"
    train: bool = True
    model_file: str | None = None

    def __post_init__(self) -> None:
        """Reject configurations that SB3 would only fail on later.

        A bad config discovered while building the first island would
        abort a run after the case has already been prepared. Validate
        everything here, before any worker or expensive evaluation
        starts.

        Steps:
          1. Normalize and check the policy name.
          2. Require a finite positive learning rate.
          3. Require positive integer sizes and a usable batch.
          4. Require positive network widths.
          5. Check the optional model-file override.
        """
        if not isinstance(self.policy, str):
            raise ValueError("policy must be a string")
        if self.policy.upper() not in {"SAC", "TD3", "DQN"}:
            raise ValueError("policy must be one of SAC, TD3 or DQN")

        rate = float(self.learning_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite")

        positive = {
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "learning_steps": self.learning_steps,
            "reward_window": self.reward_window,
        }
        for name, value in positive.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if self.buffer_size < self.batch_size:
            raise ValueError("buffer_size must be at least batch_size")

        if not self.net_arch:
            raise ValueError("net_arch must contain at least one layer")
        for width in self.net_arch:
            if isinstance(width, bool) or not isinstance(width, int):
                raise ValueError("net_arch entries must be integers")
            if width <= 0:
                raise ValueError("net_arch entries must be positive")

        if self.model_file is not None and not isinstance(
            self.model_file, str
        ):
            raise ValueError("model_file must be a string or None")


def _import_sb3() -> dict[str, Any]:
    """Import the off-policy SB3 classes on demand.

    Importing torch and SB3 is expensive and optional. Keeping the
    import inside this function lets the base package run without the
    'rl' extra and keeps the parent process free of torch until a run
    actually uses an RL island.
    """
    try:
        from stable_baselines3 import DQN, SAC, TD3
    except ImportError as exc:
        raise RuntimeError(
            "RL support requires the optional 'rl' extra: "
            "pip install 'hydroflow-opt[rl]'"
        ) from exc
    return {"SAC": SAC, "TD3": TD3, "DQN": DQN}


def _model_paths(run_dir: str | Path) -> tuple[Path, Path]:
    """Return the default model and replay-buffer paths.

    The files live under ``<run_dir>/optimization/rl`` so they belong
    to the run directory and survive a resume. A single policy serves
    all islands in the MVP, so the names are not island-specific.

    Steps:
      1. Build the run-relative directory.
      2. Create it so callers can write immediately.
      3. Return ``policy.zip`` and ``policy-buffer.pkl``.
    """
    root = Path(run_dir) / "optimization" / "rl"
    root.mkdir(parents=True, exist_ok=True)
    return root / "policy.zip", root / "policy-buffer.pkl"


def _new_model(
    config: ControllerConfig,
    env: IslandControlEnv,
    seed: int,
) -> Any:
    """Create a fresh SB3 model for the configured policy.

    The common arguments keep all three algorithms comparable. SAC and
    TD3 are actor-critic methods and use one gradient step per added
    transition. DQN is a value-based method; its exploration is disabled
    in SB3 because ``RLController.act`` implements a seeded epsilon
    schedule itself.

    Steps:
      1. Resolve the algorithm class through ``_import_sb3``.
      2. Build the common keyword arguments, including the MLP shape.
      3. Add the replay-buffer arguments for SAC, TD3 and DQN.
      4. Disable DQN's internal exploration schedule.
      5. Construct and return the model.

    Args:
        config: Controller hyperparameters.
        env: Environment that defines the spaces, used on creation.
        seed: SB3 seed.

    Returns:
        A new SB3 model.
    """
    classes = _import_sb3()
    policy = config.policy.upper()

    common: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": env,
        "learning_rate": config.learning_rate,
        "policy_kwargs": {"net_arch": list(config.net_arch)},
        "verbose": 0,
        "seed": seed,
        "device": config.device,
    }
    buffer: dict[str, Any] = {
        "buffer_size": config.buffer_size,
        "learning_starts": config.learning_starts,
        "batch_size": config.batch_size,
        "train_freq": 1,
        "gradient_steps": 1,
    }

    if policy in {"SAC", "TD3"}:
        return classes[policy](**common, **buffer)

    return classes[policy](
        **common,
        **buffer,
        exploration_fraction=0.0,
        exploration_initial_eps=0.0,
        exploration_final_eps=0.0,
    )


def _load_or_create_model(
    config: ControllerConfig,
    env: IslandControlEnv,
    model_path: Path,
    buffer_path: Path,
    seed: int,
    checkpoint_policy: str | None = None,
) -> tuple[Any, bool]:
    """Load a checkpoint or build a fresh model.

    A checkpoint written by a different algorithm must not be loaded
    into the wrong class. SB3's zip files do not contain an explicit
    algorithm id, so the runner stores ``policy_id`` in its checkpoint
    state and passes it here. If the id differs, or if the zip cannot be
    read as the configured class, warn and start fresh instead of
    aborting a long run.

    Steps:
      1. Compare the checkpoint policy id with the config; warn on a
         mismatch.
      2. Create a new model when no file exists or the id mismatched.
      3. Try to load the zip with the configured SB3 class.
      4. Fall back to a new model with a warning if loading fails.
      5. Load the replay buffer when enabled and available.
      6. Return the model and a flag that says whether it is new.

    Args:
        config: Controller hyperparameters.
        env: Environment used to rebuild the policy.
        model_path: Model zip to load or replace.
        buffer_path: Replay-buffer pickle.
        seed: Seed for a fresh model.
        checkpoint_policy: Optional policy id from checkpoint state.

    Returns:
        ``(model, created)`` where ``created`` is true for a new model.
    """
    classes = _import_sb3()
    policy = config.policy.upper()

    if checkpoint_policy is not None:
        stored = str(checkpoint_policy).upper()
        if stored != policy:
            warnings.warn(
                f"checkpoint policy {stored!r} does not match configured "
                f"policy {policy!r}; creating a fresh model",
                RuntimeWarning,
                stacklevel=2,
            )
            return _new_model(config, env, seed), True

    if not model_path.exists():
        return _new_model(config, env, seed), True

    try:
        model = classes[policy].load(
            model_path,
            env=env,
            device=config.device,
        )
    except Exception as exc:
        warnings.warn(
            f"could not load policy checkpoint {model_path}: {exc}; "
            "creating a fresh model",
            RuntimeWarning,
            stacklevel=2,
        )
        return _new_model(config, env, seed), True

    buffer = getattr(model, "replay_buffer", None)
    if (
        config.replay_buffer
        and buffer is not None
        and buffer_path.exists()
    ):
        try:
            model.load_replay_buffer(buffer_path)
        except Exception as exc:
            warnings.warn(
                f"could not load replay buffer {buffer_path}: {exc}; "
                "continuing with an empty buffer",
                RuntimeWarning,
                stacklevel=2,
            )

    return model, False


def _save_model(
    model: Any,
    model_path: Path,
    buffer_path: Path,
    save_buffer: bool,
) -> None:
    """Write the policy and optionally its replay buffer.

    The files are the only controller state that survives a process
    restart. Writing both together keeps the policy and the data it was
    trained on consistent.

    Steps:
      1. Create the model's parent directory.
      2. Save the SB3 zip.
      3. If requested and a buffer exists, save the replay buffer.

    Args:
        model: SB3 model to persist.
        model_path: Destination zip.
        buffer_path: Destination replay-buffer pickle.
        save_buffer: Whether to persist the replay buffer.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    buffer = getattr(model, "replay_buffer", None)
    if save_buffer and buffer is not None:
        buffer_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_replay_buffer(buffer_path)


def _ensure_logger(model: Any) -> None:
    """Attach a silent SB3 logger before calling ``model.train``.

    SB3 creates its default logger inside ``learn``. The controller calls
    ``model.train`` directly, so a freshly constructed or freshly loaded
    model has no instance logger yet. Without one, ``train`` raises
    ``AttributeError`` while recording the learning rate. A logger with
    no output formats discards the diagnostics without writing files.

    Steps:
      1. Import the lightweight logger class.
      2. Attach it only when the model has no instance logger.
    """
    from stable_baselines3.common.logger import Logger

    if not hasattr(model, "_logger"):
        model.set_logger(Logger(None, []))


def _sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file.

    The hash is a cheap identity for a checkpoint. The runner can store
    it next to a generation without copying the weights and can detect
    whether a resume actually found the same policy.

    Steps:
      1. Open the file in binary mode.
      2. Feed it to hashlib in 1 MiB chunks.
      3. Return the hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_observation(value: Any) -> np.ndarray:
    """Validate and clip an observation to shape (6,).

    The runner builds observations with ``islands.build_observation``.
    Resume code and tests can pass a stored vector, so the controller
    validates at its own boundary. The float32 cast matches the Box
    space and avoids a dtype warning from SB3.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (OBSERVATION_SIZE,):
        raise ValueError(
            f"observation must have shape ({OBSERVATION_SIZE},)"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("observation must be finite")
    return np.clip(array, -1.0, 1.0).astype(np.float32)


def _run_relative_path(path: Path, run_dir: Path) -> str:
    """Return a POSIX path relative to the run directory.

    Checkpoint state must not contain machine-specific absolute paths:
    a run directory is often copied to another cluster before a resume.
    Models are always created inside ``run_dir``, so the normal branch
    is a simple ``relative_to``. ``relpath`` is a defensive fallback for
    a caller that points the controller at an external model file.
    """
    resolved = path.resolve()
    try:
        return resolved.relative_to(run_dir).as_posix()
    except ValueError:
        return Path(os.path.relpath(resolved, run_dir)).as_posix()


def _resolve_checkpoint_path(
    run_dir: Path, value: Any, default: Path
) -> Path:
    """Resolve a run-relative checkpoint path, or use the default.

    A checkpoint from another machine may contain an absolute path or a
    path that escapes the run directory. Neither is trusted: fall back to
    the standard location instead of writing outside the run.

    Steps:
      1. Reject a missing or non-string value.
      2. Reject an absolute path.
      3. Resolve ``run_dir / value`` and require it to stay inside the
         run directory.
      4. Return the default in every other case.
    """
    if not isinstance(value, str) or not value:
        return default

    candidate = Path(value)
    if candidate.is_absolute():
        return default

    resolved = (run_dir / candidate).resolve()
    try:
        resolved.relative_to(run_dir)
    except ValueError:
        return default
    return resolved


class RLController:
    """Persist and train one off-policy island meta-controller.

    The controller owns the only in-memory copy of the SB3 model. It is
    used from the parent process between generations: ``act`` selects
    the DE settings, the runner evolves the island, and ``record`` adds
    the resulting transition. ``learn`` then performs a small number of
    gradient steps.

    The model is never stored in a pygmo UDA or an island object. Those
    objects are pickled on every ``evolve`` call, and a torch model
    would be both slow and unsafe to serialize that way.

    Attributes:
        config: Frozen controller hyperparameters.
        run_dir: Absolute run directory used for relative checkpoint
            paths.
        model: In-memory SB3 model.
        model_path: Absolute path to the policy zip.
        buffer_path: Absolute path to the replay-buffer pickle.
    """

    def __init__(
        self,
        config: ControllerConfig,
        run_dir: str | Path,
        model: Any,
        model_path: str | Path,
        buffer_path: str | Path,
        seed: int,
        act_calls: int = 0,
        train_calls: int = 0,
    ) -> None:
        """Store the model and its persistence metadata.

        Construction is deliberately dumb; use ``load_or_create`` to
        build a controller from a run directory. The explicit
        constructor is useful for tests that inject a model.

        Args:
            config: Controller hyperparameters.
            run_dir: Run directory used for relative paths.
            model: SB3 model instance.
            model_path: Policy checkpoint path.
            buffer_path: Replay-buffer checkpoint path.
            seed: Base seed for actions and training.
            act_calls: Number of actions selected before a resume.
            train_calls: Number of update calls before a resume.
        """
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.model = model
        _ensure_logger(self.model)
        self.model_path = Path(model_path).resolve()
        self.buffer_path = Path(buffer_path).resolve()
        self.seed = int(seed)
        self.act_calls = int(act_calls)
        self.train_calls = int(train_calls)

    @classmethod
    def load_or_create(
        cls,
        config: ControllerConfig,
        run_dir: str | Path,
        seed: int,
        checkpoint_state: dict[str, Any] | None = None,
    ) -> RLController:
        """Build a controller from a checkpoint or a fresh model.

        The environment only defines the spaces; it is not rolled out.
        A fresh model is saved immediately so ``weights_hash`` and the
        checkpoint state refer to a real file from the first generation.

        Steps:
          1. Resolve the run directory and build the correct action-mode
             environment for the policy.
          2. Compute the default checkpoint paths and apply the
             optional ``config.model_file`` override.
          3. Honour a run-relative ``model_file`` or ``buffer_file``
             from the checkpoint state, which wins over the config.
          4. Load or create the model, passing the stored policy id for
             a mismatch check.
          5. Restore call counters and the seed.
          6. Save immediately when the model is new.
          7. Return the controller.

        Args:
            config: Controller hyperparameters.
            run_dir: Run directory containing the checkpoint.
            seed: Base seed for a new controller.
            checkpoint_state: Optional state from a previous run.

        Returns:
            A ready-to-use controller.
        """
        state = checkpoint_state if isinstance(checkpoint_state, dict) else {}
        directory = Path(run_dir).resolve()
        action_mode = (
            "discrete" if config.policy.upper() == "DQN" else "continuous"
        )
        env = IslandControlEnv(action_mode=action_mode)

        default_model, default_buffer = _model_paths(directory)
        configured_model = _resolve_checkpoint_path(
            directory, config.model_file, default_model
        )
        model_path = _resolve_checkpoint_path(
            directory, state.get("model_file"), configured_model
        )
        buffer_path = _resolve_checkpoint_path(
            directory, state.get("buffer_file"), default_buffer
        )

        model, created = _load_or_create_model(
            config,
            env,
            model_path,
            buffer_path,
            seed,
            checkpoint_policy=state.get("policy_id"),
        )

        controller = cls(
            config=config,
            run_dir=directory,
            model=model,
            model_path=model_path,
            buffer_path=buffer_path,
            seed=seed,
        )
        controller.load_checkpoint_state(state)

        if created:
            controller.save()

        return controller

    def act(
        self, observation: Any, *, seed: int
    ) -> int | np.ndarray:
        """Select the DE settings for the next generation.

        SAC samples from its stochastic policy, TD3 is deterministic
        plus seeded Gaussian exploration noise, and DQN follows a
        seeded epsilon-greedy schedule. The action is a pure function
        of the observation and the seed for a fixed model.

        Steps:
          1. Validate and clip the observation to shape (6,).
          2. For SAC, save the torch RNG state, seed it, predict
             stochastically and restore the state.
          3. For TD3, predict deterministically and add seeded noise
             while training.
          4. For DQN, draw epsilon and either sample a preset index or
             use the greedy action.
          5. Clip continuous actions to [-1, 1], increment
             ``act_calls`` and return.

        Args:
            observation: Six-value island summary in [-1, 1].
            seed: Seed for this decision.

        Returns:
            A float32 array of shape ``(3,)`` or a preset index.
        """
        obs = _validated_observation(observation)
        policy = self.config.policy.upper()
        seed = int(seed)

        if policy == "SAC":
            import torch

            state = torch.random.get_rng_state()
            try:
                torch.manual_seed(seed)
                action, _ = self.model.predict(obs, deterministic=False)
            finally:
                torch.random.set_rng_state(state)
            result: int | np.ndarray = np.clip(
                np.asarray(action, dtype=np.float32).reshape(3),
                -1.0,
                1.0,
            )
        elif policy == "TD3":
            action, _ = self.model.predict(obs, deterministic=True)
            values = np.asarray(action, dtype=float).reshape(3)
            if self.config.train:
                noise = np.random.default_rng(seed).normal(0.0, 0.1, 3)
                values = values + noise
            result = np.clip(values, -1.0, 1.0).astype(np.float32)
        else:
            rng = np.random.default_rng(seed)
            epsilon = max(0.05, 1.0 / (1.0 + self.act_calls / 50.0))
            if rng.random() < epsilon:
                result = int(rng.integers(0, len(ACTION_PRESETS)))
            else:
                action, _ = self.model.predict(obs, deterministic=True)
                result = int(np.asarray(action).reshape(-1)[0])

        self.act_calls += 1
        return result

    def record(
        self, observation: Any, action: Any, reward: float
    ) -> None:
        """Append one bandit transition to the replay buffer.

        The transition describes one complete generation. ``done`` is a
        float32 ``[[True]]`` because the episode has length one: there
        is no future state to bootstrap from. ``next_obs`` equals
        ``obs`` only to satisfy the replay-buffer API.

        Steps:
          1. Validate the observation, reward and action.
          2. Build one-row float32 arrays for observation and next
             observation.
          3. Build a one-element reward array and a ``[[True]]`` done
             flag.
          4. Encode the action as ``(1, 3)`` for SAC/TD3 or ``(1, 1)``
             int64 for DQN.
          5. Add the transition to ``model.replay_buffer``.

        Args:
            observation: Six-value island summary.
            action: Continuous vector or preset index from ``act``.
            reward: Progress reward from ``progress_reward``.
        """
        obs = _validated_observation(observation).reshape(1, OBSERVATION_SIZE)
        next_obs = obs.copy()

        reward_value = float(reward)
        if not math.isfinite(reward_value):
            raise ValueError("reward must be finite")

        rewards = np.array([reward_value], dtype=np.float32)
        done = np.array([[True]], dtype=np.float32)
        infos = [{}]

        policy = self.config.policy.upper()
        if policy in {"SAC", "TD3"}:
            values = np.asarray(action, dtype=np.float32).reshape(-1)
            if values.size != 3:
                raise ValueError(
                    "continuous action must contain three values"
                )
            actions: np.ndarray = np.clip(values, -1.0, 1.0).reshape(1, 3)
        else:
            if isinstance(action, (bool, np.bool_)):
                raise ValueError("DQN action must be an integer preset")
            index = int(action)
            if float(action) != float(index):
                raise ValueError("DQN action must be an integer preset")
            if not 0 <= index < len(ACTION_PRESETS):
                raise ValueError("DQN action index is out of range")
            actions = np.array([[index]], dtype=np.int64)

        buffer = getattr(self.model, "replay_buffer", None)
        if buffer is None:
            raise RuntimeError("the model has no replay buffer")

        buffer.add(obs, next_obs, actions, rewards, done, infos)

    def learn(self, *, seed: int | None = None) -> bool:
        """Run a small number of gradient steps when enough data exists.

        The guard is part of the public contract: the runner can call
        ``learn`` after every generation without special-casing warm-up.
        Returning ``False`` means "nothing happened", not "an error".

        Steps:
          1. Return False when training is disabled.
          2. Return False while the buffer is smaller than both
             ``learning_starts`` and ``batch_size``.
          3. Resolve the seed, use one torch thread and seed torch.
          4. Call ``model.train`` with the configured number of steps.
          5. Increment ``train_calls`` and return True.

        Args:
            seed: Optional explicit seed; defaults to a counter-derived
                value so repeated calls differ but stay reproducible.

        Returns:
            True if an update ran, False otherwise.
        """
        if not self.config.train:
            return False

        minimum = max(
            self.config.learning_starts,
            self.config.batch_size,
        )
        if self.buffer_size() < minimum:
            return False

        import torch

        effective_seed = (
            self.seed + self.train_calls if seed is None else int(seed)
        )
        torch.set_num_threads(1)
        torch.manual_seed(effective_seed)

        self.model.train(
            gradient_steps=self.config.learning_steps,
            batch_size=self.config.batch_size,
        )
        self.train_calls += 1
        return True

    def save(self) -> str:
        """Persist the policy and replay buffer and return the hash.

        Saving is explicit rather than automatic so the runner controls
        when a potentially large buffer is written. The hash is derived
        from the exact zip bytes on disk.

        Steps:
          1. Save the model and, when enabled, the replay buffer.
          2. Compute the SHA-256 of the model zip.
          3. Return the digest.

        Returns:
            The hexadecimal SHA-256 of the model zip.
        """
        _save_model(
            self.model,
            self.model_path,
            self.buffer_path,
            save_buffer=self.config.replay_buffer,
        )
        digest = self.weights_hash()
        if digest is None:
            raise RuntimeError("model file was not written")
        return digest

    def weights_hash(self) -> str | None:
        """Return the SHA-256 of the on-disk model, or None.

        A missing file is a normal state before the first save, not an
        error. The runner uses ``None`` to decide whether a checkpoint
        contains usable weights.
        """
        if not self.model_path.exists():
            return None
        return _sha256(self.model_path)

    def buffer_size(self) -> int:
        """Return the number of transitions currently stored.

        DQN and SAC/TD3 share the same replay-buffer interface. A model
        without a buffer reports zero so warm-up checks stay simple.
        """
        buffer = getattr(self.model, "replay_buffer", None)
        if buffer is None:
            return 0
        if hasattr(buffer, "size"):
            return int(buffer.size())
        return len(buffer)

    def checkpoint_state(self) -> dict[str, Any]:
        """Return the JSON-serializable state needed for a resume.

        The state stores paths relative to ``run_dir`` so a run can be
        copied to another machine. Weights and buffer data stay in
        their files; this dictionary is small enough for the runner's
        normal checkpoint.

        Steps:
          1. Convert the model and buffer paths to run-relative POSIX
             strings.
          2. Read the current weight hash.
          3. Return schema version, policy id, paths, hash, buffer size
             and call counters.

        Returns:
            A dictionary suitable for the runner checkpoint.
        """
        buffer_file = (
            _run_relative_path(self.buffer_path, self.run_dir)
            if self.config.replay_buffer
            else None
        )
        return {
            "schema_version": 1,
            "policy_id": self.config.policy.upper(),
            "model_file": _run_relative_path(
                self.model_path, self.run_dir
            ),
            "buffer_file": buffer_file,
            "weights_hash": self.weights_hash(),
            "buffer_size": self.buffer_size(),
            "act_calls": self.act_calls,
            "train_calls": self.train_calls,
            "seed": self.seed,
        }

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Restore counters and the seed from checkpoint state.

        Old checkpoints may lack fields. A resume must never fail just
        because a counter was added in a later version, so every key is
        optional and every value is type-checked.

        Steps:
          1. Ignore a non-dictionary payload.
          2. Restore non-negative integer ``act_calls`` and
             ``train_calls``.
          3. Restore an integer ``seed``.
        """
        if not isinstance(state, dict):
            return

        for name in ("act_calls", "train_calls"):
            value = state.get(name)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
            ):
                setattr(self, name, value)

        seed = state.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool):
            self.seed = seed
