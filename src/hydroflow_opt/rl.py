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


def _merge_population(
    pop: pg.population,
    candidates: list[tuple[np.ndarray, list[float]]],
) -> pg.population:
    """Keep the best individuals from the old population and proposals.

    Parents and proposals compete together, and the population size
    stays constant. push_back with an explicit fitness does not evaluate
    the problem again, so the one-evaluation-per-proposal invariant
    stays intact.

    Steps:
      1. Start from list(zip(pop.get_x(), pop.get_f())).
      2. Append the candidates as (x, [fitness]).
      3. Sort ascending by fitness[0] because we minimize.
      4. Build a new pg.population(pop.problem, 0).
      5. push_back(x, fitness) for the best len(pop) pairs.
      6. Return the new population.
    """
    size = len(pop)

    combined: list[tuple[np.ndarray, list[float]]] = [
        (x, list(fitness))
        for x, fitness in zip(pop.get_x(), pop.get_f())
    ]
    combined.extend(candidates)

    combined.sort(key=lambda item: item[1][0])

    merged = pg.population(pop.problem, 0)
    for x, fitness in combined[:size]:
        merged.push_back(x, fitness)

    return merged


def _collect_proposals(
    model: Any, env: DesignEnv, count: int
) -> list[tuple[np.ndarray, list[float]]]:
    """Evaluate count proposals without updating the policy.

    This is the evaluation-only path (spec.train is false) and a
    convenient test helper. The environment appends every proposal to
    env.candidates; the returned slice contains only the new ones.

    Steps:
      1. Remember how many candidates already exist.
      2. Reset the environment to the champion observation.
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

    One generation reads the island champion, proposes exactly
    population_size designs through DesignEnv, merges them into the
    population, and writes the updated model to disk.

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

        One call performs exactly len(pop) evaluations. The model file
        is the only persistent state; the UDA itself stays picklable.

        Steps:
          1. Import torch lazily and use one thread per worker.
          2. If the device is cuda, pin this island to one GPU.
          3. Read the bounds from the population problem.
          4. Build a DesignEnv around the island champion.
          5. Load or create the model.
          6. Train for len(pop) steps or collect proposals only.
          7. Merge the old population and the proposals.
          8. Save the model and, if enabled, the replay buffer.
          9. Return the merged population.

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
        env = DesignEnv(
            evaluate=pop.problem.fitness,
            lb=lb,
            ub=ub,
            base_x=pop.champion_x,
            base_f=float(pop.champion_f[0]),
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

        merged = _merge_population(pop, candidates)

        _save_model(
            model,
            self.model_path,
            self.buffer_path,
            save_buffer=spec.replay_buffer,
        )

        return merged
