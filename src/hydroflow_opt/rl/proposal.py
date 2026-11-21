"""Stable-Baselines3 policy and pygmo UDA for learned design proposals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pygmo as _pygmo  # type: ignore[import-untyped]

from hydroflow_opt.rl_env import DesignEnv

pg: Any = _pygmo

__all__ = ["RLProposalUDA", "RLSpec"]


@dataclass(frozen=True)
class RLSpec:
    """Hyperparameters for the learned design-proposal policy.

    The defaults target a small MLP on CPU. SAC and TD3 use the replay
    buffer fields; PPO uses n_steps instead. step_scale is the fraction
    of the design-box width that one unit of action may cover.
    """

    algo: str = "sac"
    learning_rate: float = 3.0e-4
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 100
    net_arch: tuple[int, ...] = (64, 64)
    train: bool = True
    step_scale: float = 0.1
    device: str = "cpu"
    replay_buffer: bool = True
    n_steps: int = 1


def _import_sb3() -> dict[str, type]:
    """Import the SB3 algorithm classes on demand.

    Importing torch and SB3 is expensive and optional. Keeping the
    import inside this function lets the base package run without the
    'rl' extra and keeps the parent process free of torch.
    """
    try:
        from stable_baselines3 import PPO, SAC, TD3
    except ImportError as exc:
        raise RuntimeError(
            "RL support requires the optional 'rl' extra: "
            "pip install 'hydroflow-opt[rl]'"
        ) from exc
    return {"ppo": PPO, "sac": SAC, "td3": TD3}


def _model_paths(
    run_dir: str | Path, island: int
) -> tuple[Path, Path]:
    """Return the model and replay-buffer paths for one island.

    The files live under ``<run_dir>/optimization/rl`` so they are part
    of the run directory and survive a resume.
    """
    root = Path(run_dir) / "optimization" / "rl"
    root.mkdir(parents=True, exist_ok=True)
    model_path = root / f"island-{island:03d}.zip"
    buffer_path = root / f"island-{island:03d}-replay.pkl"
    return model_path, buffer_path


def _new_model(spec: RLSpec, env: DesignEnv, seed: int) -> Any:
    """Create a fresh SB3 model for the environment.

    The algorithm name comes from the spec. SAC and TD3 are off-policy
    and keep a replay buffer; PPO is on-policy and must collect exactly
    n_steps per update. The network stays small because the design
    vector is low-dimensional and the evaluation budget is dominated by
    CFD.

    Steps:
      1. Resolve the algorithm class through _import_sb3().
      2. Build policy_kwargs with the requested net_arch.
      3. For SAC/TD3 pass buffer_size, learning_starts, batch_size,
         train_freq=1, gradient_steps=1 and the device.
      4. For PPO pass n_steps and a batch_size no larger than n_steps.
      5. Use verbose=0 and the given seed.
    """
    classes: dict[str, Any] = _import_sb3()
    algo = spec.algo.lower()

    if algo not in classes:
        raise ValueError(f"unknown RL algorithm: {spec.algo}")

    policy_kwargs = {"net_arch": list(spec.net_arch)}
    common: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": env,
        "learning_rate": spec.learning_rate,
        "policy_kwargs": policy_kwargs,
        "verbose": 0,
        "seed": seed,
        "device": spec.device,
    }

    if algo in {"sac", "td3"}:
        return classes[algo](
            **common,
            buffer_size=spec.buffer_size,
            learning_starts=spec.learning_starts,
            batch_size=spec.batch_size,
            train_freq=1,
            gradient_steps=1,
        )

    return classes[algo](
        **common,
        n_steps=spec.n_steps,
        batch_size=min(spec.batch_size, spec.n_steps),
    )


def _load_or_create_model(
    spec: RLSpec,
    env: DesignEnv,
    model_path: Path,
    buffer_path: Path | None,
    seed: int,
) -> Any:
    """Load the model from disk or create a new one.

    The model file is the checkpoint for the RL island. The replay
    buffer is optional but needed for an exact off-policy continuation.

    Steps:
      1. If model_path exists, load the matching SB3 class with env=env
         and device=spec.device.
      2. If the algorithm is off-policy, spec.replay_buffer is true and
         the buffer file exists, load the replay buffer.
      3. Otherwise create a new model with _new_model.
    """
    classes: dict[str, Any] = _import_sb3()
    algo = spec.algo.lower()

    if algo not in classes:
        raise ValueError(f"unknown RL algorithm: {spec.algo}")

    if not model_path.exists():
        return _new_model(spec, env, seed)

    model = classes[algo].load(
        model_path,
        env=env,
        device=spec.device,
    )

    if (
        spec.replay_buffer
        and buffer_path is not None
        and buffer_path.exists()
        and hasattr(model, "replay_buffer")
    ):
        model.load_replay_buffer(buffer_path)

    return model


def _save_model(
    model: Any,
    model_path: Path,
    buffer_path: Path | None,
    save_buffer: bool,
) -> None:
    """Write the policy and optionally the replay buffer to disk.

    pg.mp_island serializes the UDA on every evolve call, so the model
    cannot live on the UDA object; the file is the only state that
    survives.

    Steps:
      1. Create the parent directory if needed.
      2. model.save(model_path).
      3. If save_buffer is true and the model has a replay buffer, call
         model.save_replay_buffer(buffer_path).
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(model_path)

    if (
        save_buffer
        and buffer_path is not None
        and hasattr(model, "replay_buffer")
        and model.replay_buffer is not None
    ):
        buffer_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_replay_buffer(buffer_path)


def _replace_offspring(
    pop: pg.population,
    candidates: list[tuple[np.ndarray, list[float]]],
    parent_indices: list[int],
) -> pg.population:
    """Replace a parent only when its own offspring is better.

    One-to-one selection keeps every lineage alive: a good region
    cannot take over slots that belong to other individuals, and a
    proposal is judged against the individual it was derived from.

    The guards are part of the budget invariant. Without them a change
    in the SB3 rollout would silently pair a proposal with the wrong
    parent.

    Steps:
      1. Require exactly len(pop) candidates and indices.
      2. Require the indices to be unique and inside the population.
      3. Build an empty pg.population(pop.problem, 0).
      4. For each parent, push its offspring if f_offspring < f_parent,
         otherwise the parent itself. push_back with an explicit fitness
         does not evaluate the problem again.
      5. Return the new population.
    """
    size = len(pop)
    if len(candidates) != size or len(parent_indices) != size:
        raise RuntimeError(
            "an RL generation must evaluate every individual exactly once"
        )
    if len(set(parent_indices)) != size:
        raise RuntimeError("an RL generation produced duplicate parents")
    if any(index < 0 or index >= size for index in parent_indices):
        raise RuntimeError("an RL generation produced an invalid parent")

    offspring = dict(zip(parent_indices, candidates, strict=True))
    result = pg.population(pop.problem, 0)
    for index, (x, fitness) in enumerate(
        zip(pop.get_x(), pop.get_f(), strict=True)
    ):
        proposal = offspring[index]
        if proposal[1][0] < fitness[0]:
            result.push_back(proposal[0], proposal[1])
        else:
            result.push_back(x, fitness)
    return result


def _collect_proposals(
    model: Any, env: DesignEnv, count: int
) -> list[tuple[np.ndarray, list[float]]]:
    """Evaluate count proposals without updating the policy.

    This is the evaluation-only path (spec.train is false) and a
    convenient test helper. The environment appends every proposal to
    env.candidates; the returned slice contains only the new ones.

    Steps:
      1. Remember how many candidates already exist.
      2. Reset the environment to the first parent observation.
      3. For each of count steps, predict an action, evaluate it once
         and reset when the one-step episode terminates.
      4. Return the newly added candidates.
    """
    start = len(env.candidates)
    obs, _ = env.reset()

    for _ in range(count):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()

    return env.candidates[start:]


class RLProposalUDA:
    """Evolve one population with a learned proposal policy.

    One generation takes every individual as a parent, proposes exactly
    one design per individual through DesignEnv, evaluates each proposal
    once, and keeps the better of parent and proposal. The updated model
    is written to disk.

    The object must stay picklable because pg.mp_island serializes it on
    every evolve call. Keep only the spec, paths, island index and seed
    here; never hold a torch model or a Gymnasium env.
    """

    def __init__(
        self,
        spec: RLSpec,
        model_path: str | Path,
        buffer_path: str | Path | None,
        island: int,
        seed: int,
    ) -> None:
        """Store the picklable configuration of one RL island."""
        self.spec = spec
        self.model_path = Path(model_path)
        self.buffer_path = Path(buffer_path) if buffer_path else None
        self.island = island
        self.seed = seed

    def get_name(self) -> str:
        """Return the algorithm name shown by pygmo."""
        return f"RL proposal ({self.spec.algo})"

    def get_state(self) -> dict[str, Any]:
        """Return the checkpoint payload for this island.

        The policy weights live in the model file; this dict only tells
        the runner where the file is and which algorithm it belongs to.

        Steps:
          1. Return a dict with algo, model_path, buffer_path, island,
             seed and train.
        """
        buffer = str(self.buffer_path) if self.buffer_path else None
        return {
            "algo": self.spec.algo,
            "model_path": str(self.model_path),
            "buffer_path": buffer,
            "island": self.island,
            "seed": self.seed,
            "train": self.spec.train,
        }

    def evolve(self, pop: pg.population) -> pg.population:
        """Run one generation of learned design proposals.

        Every individual is a parent exactly once. The environment
        proposes one design per parent, evaluates it once, and
        _replace_offspring keeps the better of parent and proposal.

        One call performs exactly len(pop) evaluations. The model file
        is the only persistent state; the UDA itself stays picklable.

        Steps:
          1. Import torch lazily and use one thread per worker.
          2. If the device is cuda, pin this island to one GPU.
          3. Read the bounds and the current population.
          4. Build a DesignEnv with every individual as a parent.
          5. Load or create the model.
          6. Train len(pop) steps or collect proposals only.
          7. Replace a parent only when its own offspring is better.
          8. Save the model and, if enabled, the replay buffer.
          9. Return the new population.

        The budget invariant is exact: exactly len(pop) calls to
        pop.problem.fitness per generation. Do not call evaluate
        anywhere else.
        """
        import torch

        torch.set_num_threads(1)

        spec = self.spec
        if spec.device.startswith("cuda"):
            count = torch.cuda.device_count()
            if count == 0:
                raise RuntimeError(
                    "RL device is cuda but no GPU is visible"
                )
            index = self.island % count
            torch.cuda.set_device(index)
            spec = replace(spec, device=f"cuda:{index}")

        if spec.algo.lower() == "ppo":
            spec = replace(spec, n_steps=len(pop))

        lb, ub = pop.problem.get_bounds()
        parents = list(
            zip(pop.get_x(), pop.get_f()[:, 0], strict=True)
        )
        env = DesignEnv(
            evaluate=pop.problem.fitness,
            lb=lb,
            ub=ub,
            parents=parents,
            sigma=spec.step_scale,
        )

        model = _load_or_create_model(
            spec,
            env,
            self.model_path,
            self.buffer_path,
            self.seed,
        )

        if spec.train:
            model.learn(
                total_timesteps=len(pop),
                reset_num_timesteps=False,
            )
            candidates = env.candidates
        else:
            candidates = _collect_proposals(model, env, len(pop))

        new_population = _replace_offspring(
            pop,
            candidates,
            env.parent_indices[-len(candidates):],
        )

        _save_model(
            model,
            self.model_path,
            self.buffer_path,
            save_buffer=spec.replay_buffer,
        )

        return new_population
