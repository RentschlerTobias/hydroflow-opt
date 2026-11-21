"""Local execution, resumable optimization, and run inspection."""

import hashlib
import json
import math
import os
import platform
import random
import secrets
import shutil
import uuid
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from hydroflow_opt.backends import (
    SubprocessBackend as SubprocessBackend,
)
from hydroflow_opt.backends import (
    backend_from_config,
    validate_execution_environment,
)
from hydroflow_opt.cases import CasePlugin, case_from_name
from hydroflow_opt.config import (
    ExecutionConfig,
    FlowOptConfig,
    OptimizationConfig,
    RLConfig,
    resolve_runtime_config,
)
from hydroflow_opt.models import (
    BackendKind,
    Candidate,
    EvaluationBackend,
    EvaluationContext,
    EvaluationResult,
    EvaluationStatus,
    ResourceRequest,
)
from hydroflow_opt.results import (
    archive_attempt,
    result_from_json,
    result_to_json,
    write_result,
)
from hydroflow_opt.rl.islands import (
    build_observation,
    fitness_scale,
    island_best,
    progress_reward,
    relative_advantage,
    stagnation_update,
)

_MANIFEST_SCHEMA = 1
_CHECKPOINT_SCHEMA = 1
_PENALTY = 1.0e12


@dataclass(frozen=True)
class RunSummary:
    """Aggregate information about a completed run."""

    total: int
    succeeded: int
    failed: int
    results_path: Path
    summary_path: Path


def run_local(
    config: FlowOptConfig,
    *,
    config_path: Path | None = None,
    backend: EvaluationBackend | None = None,
) -> RunSummary:
    """Evaluate explicit candidates with the configured isolated worker."""
    config = resolve_runtime_config(config)
    if not config.candidates:
        raise ValueError("'run' requires at least one [[candidate]] entry")
    case = case_from_name(config.case_name)
    if backend is None:
        validate_execution_environment(config)
    if backend is None and config.scratch_mode == "node_local":
        from hydroflow_opt.backends.node_local import node_local_session

        with node_local_session(config, case) as local_evaluator:
            return run_local(
                config, config_path=config_path, backend=local_evaluator
            )
    evaluator = backend or backend_from_config(config, case)
    _prepare_run(config, config_path)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(
        max_workers=config.resources.concurrent_evaluations
    ) as executor:
        results = list(executor.map(evaluator.evaluate, config.candidates))
    return _write_summary(config, results)


def run_optimization(
    config: FlowOptConfig,
    *,
    config_path: Path | None = None,
    backend: EvaluationBackend | None = None,
) -> RunSummary:
    """Start a new resumable pygmo DE optimization."""
    config = resolve_runtime_config(config)
    _validate_optimization(config)
    if backend is None:
        validate_execution_environment(config)
    pg = _import_pygmo()
    _prepare_new_optimization_run(config, config_path)
    optimization = config.optimization
    assert optimization is not None
    seed = (
        optimization.seed
        if optimization.seed is not None
        else secrets.randbits(32)
    )
    resolved = replace(
        config,
        optimization=replace(optimization, seed=seed),
    )
    resolved = _snapshot_initial_population(resolved)
    case = case_from_name(resolved.case_name)
    space = case.parameter_space(resolved.case_options)
    manifest = _new_manifest(
        resolved, case, space, _backend_name(resolved, backend)
    )
    _atomic_json(_manifest_path(resolved.run_dir), manifest)
    return _continue_optimization(resolved, manifest, pg, backend)


def resume_optimization(
    run_dir: str | Path,
    *,
    backend: EvaluationBackend | None = None,
    memory_mib_per_evaluation: int | None = None,
) -> RunSummary:
    """Continue a compatible optimization from its latest checkpoint."""
    run_path = Path(run_dir).resolve()
    manifest = _read_json(_manifest_path(run_path))
    if manifest.get("schema_version") != _MANIFEST_SCHEMA:
        raise ValueError("unsupported optimization manifest schema")
    if manifest.get("kind") != "optimization":
        raise ValueError("run is not a resumable optimization")
    if manifest.get("status") == "complete":
        return inspect_run(run_path)
    if _json_hash(manifest["config"]) != manifest.get("config_hash"):
        raise ValueError("effective run configuration does not match its hash")

    saved_config = deepcopy(manifest["config"])
    previous_memory = saved_config["resources"].get(
        "memory_mib_per_evaluation"
    )
    if memory_mib_per_evaluation is not None:
        if saved_config.get("execution", {}).get("backend") != "slurm":
            raise ValueError(
                "memory override is only supported for Slurm resume"
            )
        saved_config["resources"]["memory_mib_per_evaluation"] = (
            memory_mib_per_evaluation
        )
    config = resolve_runtime_config(
        _config_from_manifest(run_path, saved_config)
    )
    _validate_optimization(config)
    if backend is None:
        validate_execution_environment(config)
    pg = _import_pygmo()
    case = case_from_name(config.case_name)
    space = case.parameter_space(config.case_options)
    _validate_parameter_space(manifest["parameter_space"], space)

    provenance = _provenance(
        case,
        _backend_name(config, backend),
        config.scratch_dir,
        config.scratch_mode,
        config.scratch_dir_template,
        optimization=config.optimization,
    )
    compatibility_warnings = _provenance_warnings(
        manifest["provenance"][-1], provenance
    )
    for message in compatibility_warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    checkpoint = _load_checkpoint(config.run_dir, required=False)
    if checkpoint is not None:
        assert config.optimization is not None
        _validate_checkpoint(checkpoint, manifest, config.optimization)
    if memory_mib_per_evaluation is not None:
        provenance["memory_override"] = {
            "previous_config_hash": manifest["config_hash"],
            "old_mib": previous_memory,
            "new_mib": memory_mib_per_evaluation,
        }
        manifest["config"] = saved_config
        manifest["config_hash"] = _json_hash(saved_config)
    provenance["resumed_at"] = _now()
    provenance["warnings"] = compatibility_warnings
    manifest["provenance"].append(provenance)
    manifest["status"] = "running"
    if checkpoint is not None:
        manifest["evaluation_ids"] = checkpoint["evaluation_ids"]
        _sync_history(config.run_dir, checkpoint.get("history", []))
    _atomic_json(_manifest_path(config.run_dir), manifest)
    return _continue_optimization(config, manifest, pg, backend)


class _OptimizationProblem:
    """Pickle-safe pygmo UDP delegating fitness calls to a backend."""

    def __init__(
        self,
        config: FlowOptConfig,
        run_id: str,
        island: int,
        generation: int,
        phase: str,
        backend: EvaluationBackend | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.island = island
        self.generation = generation
        self.phase = phase
        self.backend = backend
        self.position = 0
        self.space = case_from_name(config.case_name).parameter_space(
            config.case_options
        )

    def fitness(self, vector: list[float]) -> list[float]:
        position = self.position
        self.position += 1
        if self.phase == "initial":
            candidate_id = f"island-{self.island:03d}-initial-{position:03d}"
        else:
            candidate_id = (
                f"island-{self.island:03d}-generation-"
                f"{self.generation:06d}-trial-{position:03d}"
            )
        context = EvaluationContext(
            run_id=self.run_id,
            island=self.island,
            generation=self.generation,
            phase=self.phase,
            position=position,
        )
        candidate = Candidate(
            id=candidate_id,
            parameters=self.space.decode(tuple(vector)),
        )
        evaluator = self.backend or backend_from_config(
            self.config, case_from_name(self.config.case_name)
        )
        result = _evaluate_optimization_candidate(
            self.config, evaluator, candidate, context
        )
        return [result.objective if result.objective is not None else _PENALTY]

    def get_bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return self.space.lower_bounds, self.space.upper_bounds


def inspect_run(run_dir: str | Path) -> RunSummary:
    """Read a completed run summary from disk."""
    summary_path = Path(run_dir) / "summary.json"
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    return RunSummary(
        total=int(raw["total"]),
        succeeded=int(raw["succeeded"]),
        failed=int(raw["failed"]),
        results_path=Path(raw["results_path"]),
        summary_path=Path(raw["summary_path"]),
    )


class _InitializePopulation:
    """Construct and evaluate one population inside a pygmo worker."""

    def __init__(self, size: int, seed: int) -> None:
        self.size = size
        self.seed = seed

    def evolve(self, population: Any) -> Any:
        """Populate the supplied problem using its stable island seed."""
        pg = _import_pygmo()
        return pg.population(population.problem, self.size, seed=self.seed)


def _continue_optimization(
    config: FlowOptConfig,
    manifest: dict[str, Any],
    pg: Any,
    backend: EvaluationBackend | None,
) -> RunSummary:
    if backend is None and config.scratch_mode == "node_local":
        from hydroflow_opt.backends.node_local import node_local_session

        with node_local_session(
            config, case_from_name(config.case_name)
        ) as evaluator:
            return _continue_optimization(config, manifest, pg, evaluator)
    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    checkpoint = _load_checkpoint(config.run_dir, required=False)
    if checkpoint is None:
        checkpoint = {
            "schema_version": _CHECKPOINT_SCHEMA,
            "run_id": manifest["run_id"],
            "islands": [],
            "migrants_db": [],
            "evaluation_ids": [],
            "history": [],
        }
    _validate_checkpoint(checkpoint, manifest, optimization)
    workers = min(
        optimization.islands, config.resources.concurrent_evaluations
    )
    pg.mp_island.init_pool(processes=workers)
    if pg.mp_island.get_pool_size() != workers:
        pg.mp_island.resize_pool(workers)
    _initialize_populations(config, manifest, checkpoint, pg, backend)

    rl_enabled = _is_rl_enabled(optimization)
    controller: Any = None
    space: Any = None
    if rl_enabled:
        # The controller is a parent-process object. It is created only
        # after every island has a population, because its first
        # observation and fitness scale come from those populations.
        _ensure_rl_state(checkpoint, optimization)
        _save_checkpoint(config.run_dir, checkpoint)
        space = case_from_name(config.case_name).parameter_space(
            config.case_options
        )
        controller = _prepare_controller(config, checkpoint, manifest)

    completed_generation = min(
        int(item["generation"]) for item in checkpoint["islands"]
    )
    for generation in range(
        completed_generation + 1, optimization.generations + 1
    ):
        plans = None
        actions: list[dict[str, Any]] = []
        if rl_enabled:
            assert controller is not None and space is not None
            plans, actions = _rl_plan(
                config,
                checkpoint,
                controller,
                generation,
                space,
            )
        archipelago = _build_archipelago(
            config,
            manifest,
            checkpoint,
            generation,
            pg,
            backend,
            plans=plans,
        )
        archipelago.evolve()
        archipelago.wait_check()
        new_states = [
            _population_state(
                archipelago[index].get_population(), index, generation
            )
            for index in range(optimization.islands)
        ]
        if rl_enabled:
            assert controller is not None
            _rl_finish_generation(
                config,
                checkpoint,
                controller,
                generation,
                actions,
                new_states,
                manifest,
            )
        checkpoint["islands"] = new_states
        checkpoint["migrants_db"] = _serialize_migrants(
            archipelago.get_migrants_db()
        )
        checkpoint["evaluation_ids"].extend(
            _generation_ids(optimization, generation)
        )
        checkpoint["history"].append(
            {
                "generation": generation,
                "champions": [
                    item["champion"] for item in checkpoint["islands"]
                ],
            }
        )
        _save_checkpoint(config.run_dir, checkpoint)
        _sync_history(config.run_dir, checkpoint["history"])
        manifest["evaluation_ids"] = checkpoint["evaluation_ids"]
        manifest["status"] = "running"
        _atomic_json(_manifest_path(config.run_dir), manifest)

    _write_final_state(config.run_dir, checkpoint)
    results = _read_owned_results(config, checkpoint["evaluation_ids"])
    summary = _write_summary(config, results)
    manifest["evaluation_ids"] = checkpoint["evaluation_ids"]
    manifest["status"] = "complete"
    manifest["completed_at"] = _now()
    _atomic_json(_manifest_path(config.run_dir), manifest)
    return summary


def _initialize_populations(
    config: FlowOptConfig,
    manifest: dict[str, Any],
    checkpoint: dict[str, Any],
    pg: Any,
    backend: EvaluationBackend | None,
) -> None:
    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    initial_population = (
        _load_initial_population(
            Path(optimization.initial_population_file),
            case_from_name(config.case_name).parameter_space(
                config.case_options
            ),
            optimization.population_size,
        )
        if (
            optimization.initial_population_file is not None
            and len(checkpoint["islands"]) < optimization.islands
        )
        else None
    )
    pending: dict[int, Any] = {}
    first_island = len(checkpoint["islands"])
    try:
        # Submit every island before waiting; population construction itself
        # performs fitness calls and must therefore happen in the worker.
        for island in range(first_island, optimization.islands):
            problem = pg.problem(
                _OptimizationProblem(
                    config, manifest["run_id"], island, 0, "initial", backend
                )
            )
            population = pg.population(problem, 0)
            seed = _derived_seed(optimization.seed, "population", island, 0)
            if initial_population is None:
                worker = pg.island(
                    udi=pg.mp_island(),
                    algo=pg.algorithm(
                        _InitializePopulation(
                            optimization.population_size, seed
                        )
                    ),
                    pop=population,
                )
                pending[island] = worker
                worker.evolve()
            else:
                selected = random.Random(seed).sample(
                    initial_population, optimization.population_size
                )
                for vector, fitness in selected:
                    population.push_back(vector, [fitness])
                pending[island] = population

        # Checkpoints remain an ordered prefix, even if workers finish in a
        # different order. Candidate outcome files independently support reuse.
        for island, item in pending.items():
            if initial_population is None:
                item.wait_check()
                population = item.get_population()
                checkpoint["evaluation_ids"].extend(
                    _initial_ids(island, optimization.population_size)
                )
            else:
                population = item
            checkpoint["islands"].append(
                _population_state(population, island, 0)
            )
            _save_checkpoint(config.run_dir, checkpoint)
            manifest["evaluation_ids"] = checkpoint["evaluation_ids"]
            _atomic_json(_manifest_path(config.run_dir), manifest)
    finally:
        if initial_population is None:
            # wait() drains tasks without rethrowing their algorithm errors,
            # preserving the original worker or checkpoint exception.
            for worker in pending.values():
                worker.wait()


def _is_rl_enabled(optimization: OptimizationConfig) -> bool:
    """Return whether this run uses the RL island meta-controller.

    The MVP has pure DE and pure RL runs. Keeping the predicate in one
    place makes it obvious that mixed islands are intentionally absent.
    """
    return optimization.algorithm == "rl"


def _ensure_rl_state(
    checkpoint: dict[str, Any],
    optimization: OptimizationConfig,
) -> None:
    """Create or repair the RL block of an optimization checkpoint.

    The block holds everything that is not part of an island population:
    the policy location, the reward bookkeeping, the per-island
    observations and the action log. A fresh run creates it after the
    initial populations exist, because the observation needs their
    fitness values. A resume keeps every existing value and only fills
    keys that a newer version added.

    Steps:
      1. Compute defaults from the current island populations.
      2. Create ``checkpoint["rl"]`` if it is missing.
      3. Fill missing top-level keys without touching existing actions,
         island bests or stagnation counters.
      4. Fill missing nested RNG counters for an older checkpoint.
    """
    assert optimization.seed is not None
    states = checkpoint["islands"]
    if not states:
        raise ValueError("RL state requires initialized islands")

    base_seed = _derived_seed(optimization.seed, "rl", 0, 0)
    defaults: dict[str, Any] = {
        "schema_version": 1,
        "policy_id": optimization.rl.policy.upper(),
        "model_file": "optimization/rl/policy.zip",
        "buffer_file": "optimization/rl/policy-buffer.pkl",
        "weights_hash": None,
        "buffer_size": 0,
        "rng_state": {
            "base_seed": base_seed,
            "act_calls": 0,
            "train_calls": 0,
        },
        "fitness_scale": fitness_scale(states),
        "island_best": [island_best(state) for state in states],
        "stagnation": [0] * len(states),
        "actions": [],
    }

    state = checkpoint.get("rl")
    if not isinstance(state, dict):
        state = {}
        checkpoint["rl"] = state

    for key, value in defaults.items():
        state.setdefault(key, value)

    rng = state.get("rng_state")
    if not isinstance(rng, dict):
        rng = {}
        state["rng_state"] = rng
    for key, value in defaults["rng_state"].items():
        rng.setdefault(key, value)


def _prepare_controller(
    config: FlowOptConfig,
    checkpoint: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> Any:
    """Load or create the off-policy controller for this run.

    The controller is imported lazily: a DE run must remain usable
    without Gymnasium, Stable-Baselines3 or torch. The checkpoint stores
    run-relative paths and nested RNG counters; the controller expects
    the counters flattened into its own state dictionary.

    Steps:
      1. Map the TOML RL settings onto ``ControllerConfig``.
      2. Flatten ``rng_state`` into seed, act_calls and train_calls.
      3. Warn when the checkpoint names a policy file that is gone.
      4. Load or create the model, restore counters and seed.
      5. Save immediately so the checkpoint has a concrete weight hash.
      6. Publish the hash in the checkpoint and the latest provenance.
    """
    from hydroflow_opt.rl.controller import (
        ControllerConfig,
        RLController,
    )

    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    settings = optimization.rl
    controller_config = ControllerConfig(
        policy=settings.policy,
        learning_rate=settings.learning_rate,
        batch_size=settings.batch_size,
        buffer_size=settings.buffer_size,
        learning_starts=settings.learning_starts,
        learning_steps=settings.learning_steps,
        reward_window=settings.reward_window,
        net_arch=settings.net_arch,
        replay_buffer=settings.replay_buffer,
        device=settings.device,
        train=settings.train,
        model_file=settings.model_file,
    )

    rl_state = checkpoint["rl"]
    rng = rl_state.get("rng_state", {})
    controller_state = {
        **rl_state,
        "seed": rng.get(
            "base_seed",
            _derived_seed(optimization.seed, "rl", 0, 0),
        ),
        "act_calls": rng.get("act_calls", 0),
        "train_calls": rng.get("train_calls", 0),
    }

    model_file = controller_state.get("model_file")
    if isinstance(model_file, str) and model_file:
        model_path = Path(model_file)
        if not model_path.is_absolute():
            model_path = config.run_dir / model_path
        if not model_path.exists():
            warnings.warn(
                f"RL policy checkpoint {model_path} is missing; "
                "creating a fresh policy",
                RuntimeWarning,
                stacklevel=2,
            )

    controller = RLController.load_or_create(
        controller_config,
        config.run_dir,
        controller_state["seed"],
        checkpoint_state=controller_state,
    )
    digest = controller.save()
    rl_state["weights_hash"] = digest
    rl_state["buffer_size"] = controller.buffer_size()
    rl_state["schema_version"] = 1
    rl_state["policy_id"] = controller_config.policy.upper()

    if manifest is not None:
        provenance = manifest.get("provenance")
        if isinstance(provenance, list) and provenance:
            latest = provenance[-1]
            if isinstance(latest, dict):
                rl_provenance = latest.get("rl")
                if isinstance(rl_provenance, dict):
                    rl_provenance["weights_hash"] = digest

    return controller


def _rl_plan(
    config: FlowOptConfig,
    checkpoint: dict[str, Any],
    controller: Any,
    generation: int,
    space: Any,
) -> tuple[dict[int, Any], list[dict[str, Any]]]:
    """Ask the controller for one DE plan per island.

    Each island contributes one observation and one action. The
    observation is stored exactly as it was passed to ``act`` so the
    transition recorded after the generation is the one the policy
    actually saw.

    Steps:
      1. Build the six-value observation from the island checkpoint.
      2. Act with a seed derived from island and generation.
      3. Decode a continuous action, or index the DQN preset table.
      4. Return the plans keyed by island and a JSON-safe action log.
    """
    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    rl_state = checkpoint["rl"]

    from hydroflow_opt.rl.env import (
        ACTION_PRESETS,
        decode_continuous_action,
    )

    plans: dict[int, Any] = {}
    actions: list[dict[str, Any]] = []
    for island, state in enumerate(checkpoint["islands"]):
        observation = build_observation(
            state,
            previous_best=rl_state["island_best"][island],
            stagnation=rl_state["stagnation"][island],
            generation=generation,
            horizon=optimization.generations,
            scale=rl_state["fitness_scale"],
            lower_bounds=space.lower_bounds,
            upper_bounds=space.upper_bounds,
        )
        action = controller.act(
            observation,
            seed=_derived_seed(
                optimization.seed, "rl", island, generation
            ),
        )

        if optimization.rl.policy.upper() == "DQN":
            index = int(action)
            de_action = ACTION_PRESETS[index]
            raw_action: int | list[float] = index
        else:
            de_action = decode_continuous_action(action)
            raw_action = [float(value) for value in action]

        plans[island] = de_action
        actions.append(
            {
                "generation": generation,
                "island": island,
                "action": raw_action,
                "de_action": {
                    "label": de_action.label,
                    "f": de_action.f,
                    "cr": de_action.cr,
                    "variant": de_action.variant,
                },
                "observation": [
                    float(value) for value in observation
                ],
            }
        )

    return plans, actions


def _rl_finish_generation(
    config: FlowOptConfig,
    checkpoint: dict[str, Any],
    controller: Any,
    generation: int,
    actions: list[dict[str, Any]],
    new_states: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    """Record one generation, update bookkeeping and persist the policy.

    The reward is computed once per island from the old and new best
    fitness. Advantages are centered across islands so a large objective
    scale does not swamp the critic. The policy is saved after every
    generation; a crash then loses at most the in-flight generation.

    Steps:
      1. Compute raw progress and centered advantage per island.
      2. Record one transition per stored action with its island reward.
      3. Add before/after fitness and reward fields to the action log.
      4. Update island bests, stagnation counters and the fitness scale.
      5. Append the actions to the run log.
      6. Call ``learn`` when the reward window is due.
      7. Save the policy and merge the controller state into the
         checkpoint, keeping the RNG counters nested.
    """
    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    rl_state = checkpoint["rl"]

    previous_bests = list(rl_state["island_best"])
    if len(previous_bests) != len(new_states):
        raise RuntimeError("RL island best list has the wrong length")

    new_bests = [island_best(state) for state in new_states]
    raw = [
        progress_reward(previous_bests[island], new_bests[island])
        for island in range(len(new_states))
    ]
    advantage = relative_advantage(raw)

    for entry in actions:
        island = int(entry["island"])
        reward = float(advantage[island])
        controller.record(entry["observation"], entry["action"], reward)
        entry["f_before"] = float(previous_bests[island])
        entry["f_after"] = float(new_bests[island])
        entry["reward_raw"] = float(raw[island])
        entry["reward"] = reward

    previous_stagnation = list(rl_state["stagnation"])
    rl_state["island_best"] = [float(value) for value in new_bests]
    rl_state["stagnation"] = [
        stagnation_update(
            previous_bests[island],
            new_bests[island],
            previous_stagnation[island],
        )
        for island in range(len(new_states))
    ]
    rl_state["fitness_scale"] = fitness_scale(new_states)
    rl_state["actions"].extend(actions)

    if generation % optimization.rl.reward_window == 0:
        controller.learn(
            seed=_derived_seed(
                optimization.seed, "rl", "learn", generation
            )
        )

    digest = controller.save()
    state = controller.checkpoint_state()
    for key in (
        "schema_version",
        "policy_id",
        "model_file",
        "buffer_file",
        "weights_hash",
        "buffer_size",
    ):
        if key in state:
            rl_state[key] = state[key]
    rl_state["rng_state"] = {
        "base_seed": state["seed"],
        "act_calls": state["act_calls"],
        "train_calls": state["train_calls"],
    }

    provenance = manifest.get("provenance")
    if isinstance(provenance, list) and provenance:
        latest = provenance[-1]
        if isinstance(latest, dict):
            rl_provenance = latest.get("rl")
            if isinstance(rl_provenance, dict):
                rl_provenance["weights_hash"] = digest


def _build_archipelago(
    config: FlowOptConfig,
    manifest: dict[str, Any],
    checkpoint: dict[str, Any],
    generation: int,
    pg: Any,
    backend: EvaluationBackend | None,
    plans: dict[int, Any] | None = None,
) -> Any:
    optimization = config.optimization
    assert optimization is not None and optimization.seed is not None
    archipelago = pg.archipelago(t=pg.fully_connected())
    archipelago.set_migrant_handling(
        getattr(pg.migrant_handling, optimization.migrant_handling)
    )
    for island, state in enumerate(checkpoint["islands"]):
        problem = pg.problem(
            _OptimizationProblem(
                config,
                manifest["run_id"],
                island,
                generation,
                "trial",
                backend,
            )
        )
        population = pg.population(problem)
        for vector, fitness in zip(state["x"], state["f"], strict=True):
            population.push_back(vector, fitness)
        # RL islands use the plan selected from the current island
        # state. DE islands keep the configured F/CR and the pygmo
        # default variant=2. Passing variant explicitly for DE does not
        # change its results; it only makes the two branches symmetric.
        plan = None if plans is None else plans.get(island)
        if plan is None:
            differential_weight = optimization.differential_weight
            crossover_rate = optimization.crossover_rate
            variant = 2
            purpose = "de"
        else:
            differential_weight = plan.f
            crossover_rate = plan.cr
            variant = plan.variant
            purpose = "rl"
        algorithm = pg.algorithm(
            pg.de(
                gen=1,
                F=differential_weight,
                CR=crossover_rate,
                variant=variant,
                seed=_derived_seed(
                    optimization.seed, purpose, island, generation
                ),
            )
        )
        archipelago.push_back(
            pg.island(udi=pg.mp_island(), algo=algorithm, pop=population)
        )
    if checkpoint["migrants_db"]:
        archipelago.set_migrants_db(
            _deserialize_migrants(checkpoint["migrants_db"])
        )
    return archipelago


def _load_initial_population(
    path: Path,
    space: Any,
    population_size: int,
) -> list[tuple[list[float], float]]:
    """Load reusable ``identifier: [vector, objective]`` seed records."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(
            f"cannot read initial population file: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"initial population file is not valid JSON: {path}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError("initial population file must contain a JSON object")

    dimension = len(space.names)
    records: list[tuple[list[float], float]] = []
    for identifier, record in raw.items():
        if (
            not isinstance(record, list)
            or len(record) != 2
            or not isinstance(record[0], list)
        ):
            raise ValueError(
                f"initial population record {identifier!r} must be "
                "[vector, objective]"
            )
        try:
            vector = [float(value) for value in record[0]]
            objective = float(record[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"initial population record {identifier!r} is not numerical"
            ) from exc
        if len(vector) != dimension:
            raise ValueError(
                f"initial population record {identifier!r} has dimension "
                f"{len(vector)}, expected {dimension}"
            )
        if not math.isfinite(objective) or not all(
            math.isfinite(value) for value in vector
        ):
            raise ValueError(
                f"initial population record {identifier!r} is not finite"
            )
        for value, lower, upper in zip(
            vector,
            space.lower_bounds,
            space.upper_bounds,
            strict=True,
        ):
            tolerance = 1.0e-7 * max(1.0, abs(lower), abs(upper))
            if value < lower - tolerance or value > upper + tolerance:
                raise ValueError(
                    f"initial population record {identifier!r} is outside "
                    "the parameter bounds"
                )
        records.append((vector, objective))

    if len(records) < population_size:
        raise ValueError(
            "initial population file contains fewer records than "
            "optimization.population_size"
        )
    return records


def _population_state(population: Any, island: int, generation: int) -> dict:
    return {
        "island": island,
        "generation": generation,
        "x": population.get_x().tolist(),
        "f": population.get_f().tolist(),
        "champion": {
            "x": population.champion_x.tolist(),
            "f": population.champion_f.tolist(),
        },
    }


def _serialize_migrants(database: list[Any]) -> list[dict[str, Any]]:
    return [
        {"ids": ids.tolist(), "x": x.tolist(), "f": f.tolist()}
        for ids, x, f in database
    ]


def _deserialize_migrants(database: list[dict[str, Any]]) -> list[Any]:
    import numpy as np

    return [
        (
            np.asarray(item["ids"], dtype=np.uint64),
            np.asarray(item["x"], dtype=float),
            np.asarray(item["f"], dtype=float),
        )
        for item in database
    ]


def _write_final_state(run_dir: Path, checkpoint: dict[str, Any]) -> None:
    optimization_dir = run_dir / "optimization"
    populations = {
        "schema_version": 1,
        "populations": checkpoint["islands"],
    }
    champions = [item["champion"] for item in checkpoint["islands"]]
    overall = min(champions, key=lambda item: item["f"][0])
    _atomic_json(optimization_dir / "final-populations.json", populations)
    _atomic_json(
        optimization_dir / "champions.json",
        {"schema_version": 1, "islands": champions, "overall": overall},
    )
    rl_state = checkpoint.get("rl")
    if isinstance(rl_state, dict):
        _atomic_json(
            optimization_dir / "rl" / "actions.json",
            {
                "schema_version": 1,
                "policy": rl_state.get("policy_id"),
                "weights_hash": rl_state.get("weights_hash"),
                "actions": rl_state.get("actions", []),
            },
        )


def _validate_optimization(config: FlowOptConfig) -> None:
    if config.optimization is None:
        raise ValueError("'optimize' requires an [optimization] table")
    if config.optimization.islands > config.resources.concurrent_evaluations:
        raise ValueError(
            "optimization.islands must not exceed "
            "resources.concurrent_evaluations"
        )
    if config.optimization.algorithm == "rl":
        # Check optional dependencies before a run directory is created,
        # so a missing RL extra cannot leave a half-prepared run behind.
        _require_rl_dependencies()


def _require_rl_dependencies() -> None:
    """Fail early when the RL extra is not importable.

    The base package only needs numpy and pygmo. Gymnasium and
    Stable-Baselines3 are optional, and importing them for a DE run
    would slow every start and may fail on clusters without torch.

    Steps:
      1. Import each optional module by name.
      2. Convert an ImportError into one actionable RuntimeError.
    """
    try:
        import gymnasium  # noqa: F401
        import stable_baselines3  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "optimization.algorithm='rl' requires the optional 'rl' "
            "extra: pip install 'hydroflow-opt[rl]'"
        ) from exc


def _prepare_new_optimization_run(
    config: FlowOptConfig, config_path: Path | None
) -> None:
    if config.run_dir.exists() and any(config.run_dir.iterdir()):
        raise ValueError(
            f"optimization run directory is not empty: {config.run_dir}"
        )
    _prepare_run(config, config_path)
    (config.run_dir / "optimization").mkdir(parents=True, exist_ok=True)


def _snapshot_initial_population(config: FlowOptConfig) -> FlowOptConfig:
    """Copy seed data into the run so resume does not depend on its source."""
    optimization = config.optimization
    assert optimization is not None
    if optimization.initial_population_file is None:
        return config
    source = Path(optimization.initial_population_file)
    destination = (
        config.run_dir / "optimization" / "initial-population.json"
    ).resolve()
    try:
        shutil.copy2(source, destination)
    except OSError as exc:
        raise ValueError(
            f"cannot snapshot initial population file: {source}"
        ) from exc
    return replace(
        config,
        optimization=replace(
            optimization,
            initial_population_file=str(destination),
        ),
    )


def _prepare_run(config: FlowOptConfig, config_path: Path | None) -> None:
    config.run_dir.mkdir(parents=True, exist_ok=True)
    if config.scratch_mode != "node_local":
        config.scratch_dir.mkdir(parents=True, exist_ok=True)
    if config_path is not None:
        shutil.copy2(config_path, config.run_dir / "config.toml")


def _new_manifest(
    config: FlowOptConfig,
    case: CasePlugin,
    space: Any,
    backend_name: str,
) -> dict[str, Any]:
    effective = _effective_config(config)
    provenance = _provenance(
        case,
        backend_name,
        config.scratch_dir,
        config.scratch_mode,
        config.scratch_dir_template,
        optimization=config.optimization,
    )
    provenance["started_at"] = _now()
    return {
        "schema_version": _MANIFEST_SCHEMA,
        "kind": "optimization",
        "run_id": uuid.uuid4().hex,
        "status": "running",
        "created_at": _now(),
        "config": effective,
        "config_hash": _json_hash(effective),
        "parameter_space": {
            "names": list(space.names),
            "lower_bounds": list(space.lower_bounds),
            "upper_bounds": list(space.upper_bounds),
        },
        "reproducibility": "best_effort",
        "provenance": [provenance],
        "evaluation_ids": [],
    }


def _effective_config(config: FlowOptConfig) -> dict[str, Any]:
    assert config.optimization is not None
    scratch_template = config.scratch_dir_template
    scratch_base = config.scratch_dir_base
    if scratch_template is None:
        scratch_template = (
            str(config.scratch_dir)
            if config.scratch_mode == "node_local"
            else str(config.scratch_dir.resolve())
        )
    return {
        "run_dir": str(config.run_dir.resolve()),
        "scratch_directory": {
            "template": scratch_template,
            "base_directory": (
                str(scratch_base.resolve()) if scratch_base else None
            ),
        },
        **(
            {"scratch_mode": config.scratch_mode}
            if config.scratch_mode != "shared"
            else {}
        ),
        "case_name": config.case_name,
        "case_options": config.case_options,
        "resources": asdict(config.resources),
        "execution": config.execution.as_dict(),
        "optimization": asdict(config.optimization),
    }


def _config_from_manifest(run_dir: Path, raw: dict[str, Any]) -> FlowOptConfig:
    scratch_raw = raw.get("scratch_directory")
    if not isinstance(scratch_raw, dict):
        raise ValueError("invalid scratch directory in run manifest")
    template = scratch_raw.get("template")
    base_directory = scratch_raw.get("base_directory")
    if not isinstance(template, str) or not template:
        raise ValueError("invalid scratch directory template in manifest")
    if base_directory is not None and not isinstance(base_directory, str):
        raise ValueError("invalid scratch base directory in manifest")
    scratch_base = (
        Path(base_directory) if base_directory is not None else run_dir
    )

    # Manifests from before the RL controller have no algorithm or rl
    # table. Rebuild the nested dataclass explicitly so those runs still
    # load with the MVP defaults.
    optimization_raw = dict(raw["optimization"])
    rl_raw = optimization_raw.pop("rl", None)
    rl = RLConfig(**rl_raw) if isinstance(rl_raw, dict) else RLConfig()
    optimization = OptimizationConfig(**optimization_raw, rl=rl)

    return FlowOptConfig(
        run_dir=run_dir,
        scratch_dir=run_dir / "scratch",
        case_name=str(raw["case_name"]),
        case_options=dict(raw["case_options"]),
        resources=ResourceRequest(**raw["resources"]),
        execution=ExecutionConfig(
            backend=BackendKind(
                raw.get("execution", {}).get("backend", "local")
            ),
            stage_timeout_seconds=raw.get("execution", {}).get(
                "stage_timeout_seconds"
            ),
        ),
        optimization=optimization,
        scratch_dir_template=template,
        scratch_dir_base=scratch_base,
        scratch_mode=raw.get("scratch_mode", "shared"),
    )


def _provenance(
    case: CasePlugin,
    backend_name: str,
    scratch_dir: Path,
    scratch_mode: str = "shared",
    scratch_template: str | None = None,
    optimization: OptimizationConfig | None = None,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "execution_backend": backend_name,
        "scratch_directory": (
            str(scratch_dir.resolve()) if scratch_mode == "shared" else None
        ),
        **(
            {
                "scratch_mode": scratch_mode,
                "scratch_template": scratch_template,
            }
            if scratch_mode == "node_local"
            else {}
        ),
        "packages": {
            "hydroflow_opt": _package_version("hydroflow_opt"),
            "pygmo": _package_version("pygmo"),
            "numpy": _package_version("numpy"),
        },
        "case_plugin": _plugin_version(case),
    }
    if optimization is not None and optimization.algorithm == "rl":
        provenance["rl"] = {
            "stable_baselines3": _package_version("stable-baselines3"),
            "gymnasium": _package_version("gymnasium"),
            "torch": _package_version("torch"),
            "policy": optimization.rl.policy.upper(),
            "weights_hash": None,
        }
    return provenance


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _plugin_version(case: CasePlugin) -> dict[str, str]:
    module = type(case).__module__.split(".")[0]
    distributions = metadata.packages_distributions().get(module, [])
    distribution = distributions[0] if distributions else module
    return {
        "module": module,
        "distribution": distribution,
        "version": _package_version(distribution),
    }


def _provenance_warnings(
    previous: dict[str, Any], current: dict[str, Any]
) -> list[str]:
    messages: list[str] = []
    for label in (
        "python",
        "platform",
        "execution_backend",
        "packages",
        "case_plugin",
    ):
        if previous.get(label) != current.get(label):
            messages.append(
                f"resume environment differs for {label}: "
                f"{previous.get(label)!r} -> {current.get(label)!r}"
            )

    # The RL weights hash changes after every generation, so it says
    # nothing about the environment on resume. Compare the remaining RL
    # provenance fields (library versions, policy id) only.
    previous_rl = previous.get("rl")
    current_rl = current.get("rl")
    if previous_rl is not None or current_rl is not None:
        previous_versions = (
            {
                key: value
                for key, value in previous_rl.items()
                if key != "weights_hash"
            }
            if isinstance(previous_rl, dict)
            else previous_rl
        )
        current_versions = (
            {
                key: value
                for key, value in current_rl.items()
                if key != "weights_hash"
            }
            if isinstance(current_rl, dict)
            else current_rl
        )
        if previous_versions != current_versions:
            messages.append(
                "resume environment differs for rl: "
                f"{previous_versions!r} -> {current_versions!r}"
            )
    return messages


def _backend_name(
    config: FlowOptConfig, backend: EvaluationBackend | None
) -> str:
    if backend is None:
        return config.execution.backend.value
    backend_type = type(backend)
    return f"{backend_type.__module__}.{backend_type.__qualname__}"


def _validate_parameter_space(raw: dict[str, Any], space: Any) -> None:
    current = {
        "names": list(space.names),
        "lower_bounds": list(space.lower_bounds),
        "upper_bounds": list(space.upper_bounds),
    }
    if raw != current:
        raise ValueError(
            "case parameter names or bounds are incompatible with checkpoint"
        )


def _validate_checkpoint(
    checkpoint: dict[str, Any],
    manifest: dict[str, Any],
    optimization: OptimizationConfig,
) -> None:
    if checkpoint.get("schema_version") != _CHECKPOINT_SCHEMA:
        raise ValueError("unsupported optimization checkpoint schema")
    if checkpoint.get("run_id") != manifest.get("run_id"):
        raise ValueError("checkpoint does not belong to this optimization run")
    if len(checkpoint.get("islands", [])) > optimization.islands:
        raise ValueError("checkpoint contains too many islands")
    generations = {
        int(state.get("generation", -1))
        for state in checkpoint.get("islands", [])
    }
    if len(generations) > 1:
        raise ValueError("checkpoint islands are at different generations")
    dimension = len(manifest["parameter_space"]["names"])
    for state in checkpoint.get("islands", []):
        if len(state.get("x", [])) != optimization.population_size:
            raise ValueError("checkpoint population size is incompatible")
        if len(state.get("x", [])) != len(state.get("f", [])):
            raise ValueError(
                "checkpoint population vectors and fitness differ"
            )
        if any(len(vector) != dimension for vector in state.get("x", [])):
            raise ValueError(
                "checkpoint decision-vector dimension is incompatible"
            )
        if any(len(fitness) != 1 for fitness in state.get("f", [])):
            raise ValueError("checkpoint fitness dimension is incompatible")

    # The RL block is optional so checkpoints from DE runs and from
    # versions before the controller stay valid. When present, validate
    # only the cheap structural invariants; model files and weights
    # hashes are deliberately not required because a missing policy is
    # recoverable and creates a fresh model.
    rl_state = checkpoint.get("rl")
    if rl_state is not None:
        if not isinstance(rl_state, dict):
            raise ValueError("checkpoint rl state must be an object")
        if rl_state.get("schema_version") != 1:
            raise ValueError("unsupported checkpoint rl schema")
        policy_id = str(rl_state.get("policy_id", "")).upper()
        if policy_id not in {"SAC", "TD3", "DQN"}:
            raise ValueError("checkpoint rl policy id is incompatible")
        if not isinstance(rl_state.get("actions", []), list):
            raise ValueError("checkpoint rl actions must be a list")
        for key in ("island_best", "stagnation"):
            values = rl_state.get(key)
            if values is not None and (
                not isinstance(values, list)
                or len(values) != optimization.islands
            ):
                raise ValueError(
                    f"checkpoint rl {key} length is incompatible"
                )


def _derived_seed(
    base: int, purpose: str, island: int | str, generation: int
) -> int:
    value = f"{base}:{purpose}:{island}:{generation}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def _initial_ids(island: int, population_size: int) -> list[str]:
    return [
        f"island-{island:03d}-initial-{position:03d}"
        for position in range(population_size)
    ]


def _generation_ids(
    optimization: OptimizationConfig, generation: int
) -> list[str]:
    return [
        f"island-{island:03d}-generation-{generation:06d}-trial-{position:03d}"
        for island in range(optimization.islands)
        for position in range(optimization.population_size)
    ]


def _save_checkpoint(run_dir: Path, checkpoint: dict[str, Any]) -> None:
    _atomic_json(run_dir / "optimization" / "checkpoint.json", checkpoint)


def _load_checkpoint(
    run_dir: Path, *, required: bool
) -> dict[str, Any] | None:
    path = run_dir / "optimization" / "checkpoint.json"
    if not path.exists() and not required:
        return None
    return _read_json(path)


def _sync_history(run_dir: Path, history: list[dict[str, Any]]) -> None:
    path = run_dir / "optimization" / "history.jsonl"
    content = "".join(json.dumps(item) + "\n" for item in history)
    _atomic_text(path, content)


def _manifest_path(run_dir: Path) -> Path:
    return run_dir / "manifest.json"


def _read_owned_results(
    config: FlowOptConfig, evaluation_ids: list[str]
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    for candidate_id in evaluation_ids:
        evaluation_dir = config.run_dir / "evaluations" / candidate_id
        raw = _read_json(evaluation_dir / "outcome.json")
        results.append(result_from_json(raw, candidate_id, evaluation_dir))
    return results


def _evaluate_optimization_candidate(
    config: FlowOptConfig,
    backend: EvaluationBackend,
    candidate: Candidate,
    context: EvaluationContext,
) -> EvaluationResult:
    evaluation_dir = config.run_dir / "evaluations" / candidate.id
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    identity_path = evaluation_dir / "evaluation.json"
    outcome_path = evaluation_dir / "outcome.json"
    identity = {
        "candidate": asdict(candidate),
        "context": asdict(context),
        "case": {
            "name": config.case_name,
            "options": config.case_options,
        },
    }
    if identity_path.exists():
        try:
            previous = _read_json(identity_path)
        except (OSError, ValueError, json.JSONDecodeError):
            archive_attempt(evaluation_dir)
        else:
            if previous != identity:
                archive_attempt(evaluation_dir)
            elif outcome_path.exists():
                try:
                    return result_from_json(
                        _read_json(outcome_path), candidate.id, evaluation_dir
                    )
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass
    _atomic_json(identity_path, identity)
    result = backend.evaluate(candidate, context)
    write_result(outcome_path, result)
    return result


def _write_summary(
    config: FlowOptConfig, results: list[EvaluationResult]
) -> RunSummary:
    results_path = config.run_dir / "results.jsonl"
    _atomic_text(
        results_path,
        "".join(
            json.dumps(result_to_json(result)) + "\n" for result in results
        ),
    )
    succeeded = sum(
        result.status is EvaluationStatus.SUCCESS for result in results
    )
    summary = RunSummary(
        total=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        results_path=results_path,
        summary_path=config.run_dir / "summary.json",
    )
    _atomic_json(summary.summary_path, asdict(summary))
    return summary


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, default=str, indent=2) + "\n")


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return raw


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _import_pygmo() -> Any:
    try:
        import pygmo as pg  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - required in releases.
        raise RuntimeError(
            "pygmo is required for hydroflow-opt optimization"
        ) from exc
    return pg
