"""TOML configuration for case runs and pygmo island optimization."""

import math
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from string import Template
from typing import Any

from hydroflow_opt.models import BackendKind, Candidate, ResourceRequest


@dataclass(frozen=True)
class ExecutionConfig:
    """Selection of the mechanism used to launch case workers."""

    backend: BackendKind = BackendKind.LOCAL
    stage_timeout_seconds: int | None = None

    def __post_init__(self) -> None:
        """Validate the optional per-stage time budget."""
        value = self.stage_timeout_seconds
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(
                "execution.stage_timeout_seconds must be a positive integer"
            )

    def as_dict(self) -> dict[str, Any]:
        """Serialize settings without changing legacy unlimited requests."""
        result: dict[str, Any] = {"backend": self.backend.value}
        if self.stage_timeout_seconds is not None:
            result["stage_timeout_seconds"] = self.stage_timeout_seconds
        return result


@dataclass(frozen=True)
class RLConfig:
    """Settings for the off-policy island meta-controller.

    The controller does not propose design vectors. It chooses the DE
    settings (F, CR and variant) for the next generation of one island.
    Each generation therefore produces exactly one transition per
    island, which is far too little data for an on-policy learner.
    SAC, TD3 and DQN are off-policy: they keep a replay buffer and reuse
    every expensive generation many times instead of discarding it
    after one update.

    SAC and TD3 act in the continuous space ``(F, CR, variant)``. DQN
    is discrete and selects one of the eight presets from
    ``hydroflow_opt.rl.env.ACTION_PRESETS``. ``reward_window`` is a
    runner concept: the controller performs its gradient steps only
    every N generations, which gives the replay buffer time to collect
    new transitions and keeps the CPU cost predictable.

    The policy is persisted under ``<run_dir>/optimization/rl``. It is
    never stored inside a pygmo island worker, because those objects are
    pickled on every evolve call.

    Attributes:
        policy: Learner name, stored uppercase: SAC, TD3 or DQN.
        learning_rate: Optimizer learning rate.
        batch_size: Transitions per gradient step.
        buffer_size: Replay-buffer capacity in transitions.
        learning_starts: Transitions collected before the first update.
        learning_steps: Gradient steps per ``learn`` call.
        reward_window: Run ``learn`` every N generations.
        net_arch: Hidden layer widths of the MLP.
        replay_buffer: Persist and restore the replay buffer.
        device: Torch device string.
        train: False freezes the policy and only evaluates actions.
        model_file: Optional SB3 zip used as a warm start, resolved by
            the config loader relative to the configuration file.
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
        """Validate and normalize the controller configuration.

        A bad policy or network shape would otherwise surface only after
        the first expensive generation. Normalizing here also means the
        rest of the runner can compare policy ids without repeating
        ``.upper()`` everywhere.

        Steps:
          1. Uppercase and validate the policy name.
          2. Require a finite positive learning rate.
          3. Require every size field to be a positive integer.
          4. Require the replay buffer to hold at least one batch.
          5. Normalize ``net_arch`` to a tuple of positive integers.
          6. Validate the device and optional model path.
        """
        if not isinstance(self.policy, str):
            raise ValueError("optimization.rl.policy must be a string")
        policy = self.policy.upper()
        if policy not in {"SAC", "TD3", "DQN"}:
            raise ValueError(
                "optimization.rl.policy must be one of SAC, TD3 or DQN"
            )
        object.__setattr__(self, "policy", policy)

        if isinstance(self.learning_rate, bool) or not isinstance(
            self.learning_rate, (int, float)
        ):
            raise ValueError(
                "optimization.rl.learning_rate must be a number"
            )
        rate = float(self.learning_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError(
                "optimization.rl.learning_rate must be positive and finite"
            )

        sizes = {
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "learning_steps": self.learning_steps,
            "reward_window": self.reward_window,
        }
        for name, value in sizes.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"optimization.rl.{name} must be an integer"
                )
            if value < 1:
                raise ValueError(
                    f"optimization.rl.{name} must be at least one"
                )
        if self.buffer_size < self.batch_size:
            raise ValueError(
                "optimization.rl.buffer_size must be at least "
                "optimization.rl.batch_size"
            )

        try:
            widths = tuple(self.net_arch)
        except TypeError as exc:
            raise ValueError(
                "optimization.rl.net_arch must be a list or tuple of "
                "positive integers"
            ) from exc
        if not widths:
            raise ValueError(
                "optimization.rl.net_arch must contain at least one layer"
            )
        normalized: list[int] = []
        for width in widths:
            if (
                isinstance(width, bool)
                or not isinstance(width, int)
                or width < 1
            ):
                raise ValueError(
                    "optimization.rl.net_arch entries must be positive "
                    "integers"
                )
            normalized.append(width)
        object.__setattr__(self, "net_arch", tuple(normalized))

        if not isinstance(self.device, str) or not self.device:
            raise ValueError(
                "optimization.rl.device must be a non-empty string"
            )
        if not isinstance(self.replay_buffer, bool):
            raise ValueError(
                "optimization.rl.replay_buffer must be a boolean"
            )
        if not isinstance(self.train, bool):
            raise ValueError("optimization.rl.train must be a boolean")
        if self.model_file is not None and (
            not isinstance(self.model_file, str) or not self.model_file
        ):
            raise ValueError(
                "optimization.rl.model_file must be a non-empty string"
            )


@dataclass(frozen=True)
class OptimizationConfig:
    """Settings for the island-based optimization run."""

    islands: int
    population_size: int
    generations: int
    algorithm: str = "de"
    rl: RLConfig = field(default_factory=RLConfig)
    differential_weight: float = 0.8
    crossover_rate: float = 0.9
    topology: str = "fully_connected"
    seed: int | None = None
    initial_population_file: str | None = None
    migrant_handling: str = "preserve"

    def __post_init__(self) -> None:
        """Validate island, DE and algorithm settings.

        The MVP supports pure DE runs and pure RL-meta-controller runs.
        Mixed islands would need a per-island algorithm selector, a
        different checkpoint schema and a migration rule between
        dissimilar populations, so ``"mixed"`` is rejected explicitly
        instead of failing later inside pygmo.
        """
        if not isinstance(self.algorithm, str):
            raise ValueError(
                "optimization.algorithm must be 'de' or 'rl'"
            )
        algorithm = self.algorithm.lower()
        if algorithm not in {"de", "rl"}:
            raise ValueError(
                "optimization.algorithm must be 'de' or 'rl' "
                "('mixed' is not part of the MVP)"
            )
        object.__setattr__(self, "algorithm", algorithm)

        if not isinstance(self.rl, RLConfig):
            raise ValueError(
                "optimization.rl must be an RLConfig instance"
            )

        if (
            self.islands < 1
            or self.population_size < 1
            or self.generations < 1
        ):
            raise ValueError("optimization counts must be at least one")
        if self.population_size < 5:
            raise ValueError(
                "optimization.population_size must be at least five"
            )
        if not 0.0 <= self.differential_weight <= 2.0:
            raise ValueError(
                "optimization.differential_weight must be in [0, 2]"
            )
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("optimization.crossover_rate must be in [0, 1]")
        if self.topology != "fully_connected":
            raise ValueError(
                "only the 'fully_connected' topology is supported"
            )
        if self.migrant_handling not in {"preserve", "evict"}:
            raise ValueError(
                "optimization.migrant_handling must be 'preserve' or 'evict'"
            )
        if self.seed is not None and not 0 <= self.seed <= 0xFFFFFFFF:
            raise ValueError(
                "optimization.seed must be an unsigned 32-bit integer"
            )


@dataclass(frozen=True)
class FlowOptConfig:
    """Parsed configuration shared by explicit and optimized runs."""

    run_dir: Path
    scratch_dir: Path
    case_name: str
    case_options: dict[str, Any] = field(default_factory=dict)
    candidates: tuple[Candidate, ...] = ()
    resources: ResourceRequest = field(default_factory=ResourceRequest)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    optimization: OptimizationConfig | None = None
    scratch_dir_template: str | None = field(default=None, repr=False)
    scratch_dir_base: Path | None = field(default=None, repr=False)
    scratch_mode: str = "shared"

    def __post_init__(self) -> None:
        """Require an explicit memory reservation for Slurm steps."""
        if self.scratch_mode not in ("shared", "node_local"):
            raise ValueError("run.scratch_mode must be shared or node_local")
        if (
            self.scratch_mode == "node_local"
            and self.execution.backend is not BackendKind.SLURM
        ):
            raise ValueError("node_local scratch requires the Slurm backend")
        if (
            self.execution.backend is BackendKind.SLURM
            and self.resources.memory_mib_per_evaluation is None
        ):
            raise ValueError(
                "Slurm requires resources.memory_mib_per_evaluation; "
                "set it in TOML or use resume --memory-mib-per-evaluation"
            )


def load_config(
    path: str | Path, *, resolve_scratch: bool = True
) -> FlowOptConfig:
    """Load and validate a ``hydroflow-opt`` TOML configuration.

    Set ``resolve_scratch`` to false only for validation that runs outside the
    eventual execution environment, such as the ``check`` command.
    """
    config_path = Path(path).resolve()
    with config_path.open("rb") as stream:
        raw = tomllib.load(stream)

    return _parse_config(raw, config_path.parent, resolve_scratch)


def _parse_config(
    raw: dict[str, Any], base_dir: Path, resolve_scratch: bool = True
) -> FlowOptConfig:
    """Validate config data independently of its on-disk representation."""
    run = _expect_table(raw, "run")
    case = _expect_table(raw, "case")
    resources = _expect_optional_table(raw, "resources")
    execution = _expect_optional_table(raw, "execution")
    options = case.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("'case.options' must be a TOML table")

    run_dir = _resolve_path(base_dir, _expect_str(run, "directory"))
    scratch_mode = run.get("scratch_mode", "shared")
    if scratch_mode not in ("shared", "node_local"):
        raise ValueError("run.scratch_mode must be shared or node_local")
    scratch_default = (
        "${TMPDIR}/hydroflow-opt"
        if scratch_mode == "node_local"
        else str(run_dir / "scratch")
    )
    scratch_value = run.get("scratch_directory", scratch_default)
    if not isinstance(scratch_value, str) or not scratch_value:
        raise ValueError("'run.scratch_directory' must be a non-empty string")
    _validate_scratch_template(scratch_value)
    scratch_dir = (
        _resolve_scratch_template(scratch_value, base_dir)
        if resolve_scratch and scratch_mode != "node_local"
        else _resolve_path(base_dir, scratch_value)
    )
    return FlowOptConfig(
        run_dir=run_dir,
        scratch_dir=scratch_dir,
        case_name=_expect_str(case, "name"),
        case_options=dict(options),
        candidates=tuple(_parse_candidates(raw.get("candidate", []))),
        resources=ResourceRequest(
            available_cpus=_expect_positive_int(
                resources, "available_cpus", 1
            ),
            concurrent_evaluations=_expect_positive_int(
                resources, "concurrent_evaluations", 1
            ),
            memory_mib_per_evaluation=resources.get(
                "memory_mib_per_evaluation"
            ),
            mpi_ranks=_expect_positive_int(resources, "mpi_ranks", 1),
            threads_per_rank=_expect_positive_int(
                resources, "threads_per_rank", 1
            ),
        ),
        execution=_parse_execution(execution),
        optimization=_parse_optimization(raw.get("optimization"), base_dir),
        scratch_dir_template=scratch_value,
        scratch_dir_base=base_dir,
        scratch_mode=scratch_mode,
    )


def resolve_runtime_config(
    config: FlowOptConfig,
    environment: Mapping[str, str] | None = None,
) -> FlowOptConfig:
    """Resolve allocation-specific scratch variables for one invocation."""
    if (
        config.scratch_mode == "node_local"
        or config.scratch_dir_template is None
    ):
        return config
    base_dir = config.scratch_dir_base or Path.cwd()
    scratch_dir = _resolve_scratch_template(
        config.scratch_dir_template,
        base_dir,
        environment,
    )
    return replace(config, scratch_dir=scratch_dir)


def scratch_directory_variables(config: FlowOptConfig) -> tuple[str, ...]:
    """Return environment variables referenced by the scratch template."""
    if config.scratch_dir_template is None:
        return ()
    return tuple(Template(config.scratch_dir_template).get_identifiers())


def _parse_execution(raw: dict[str, Any]) -> ExecutionConfig:
    value = raw.get("backend", BackendKind.LOCAL.value)
    if not isinstance(value, str):
        raise ValueError("'execution.backend' must be a string")
    try:
        backend = BackendKind(value)
    except ValueError as exc:
        choices = ", ".join(item.value for item in BackendKind)
        raise ValueError(
            f"'execution.backend' must be one of: {choices}"
        ) from exc
    return ExecutionConfig(
        backend=backend,
        stage_timeout_seconds=raw.get("stage_timeout_seconds"),
    )


def _parse_optimization(raw: Any, base_dir: Path) -> OptimizationConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'optimization' must be a TOML table")

    rl_raw = _expect_optional_table(raw, "rl")
    policy = rl_raw.get("policy", "SAC")
    if not isinstance(policy, str) or not policy:
        raise ValueError(
            "'optimization.rl.policy' must be a non-empty string"
        )
    device = rl_raw.get("device", "cpu")
    if not isinstance(device, str) or not device:
        raise ValueError(
            "'optimization.rl.device' must be a non-empty string"
        )
    model_file = _expect_optional_model_path(rl_raw, base_dir)

    rl = RLConfig(
        policy=policy,
        learning_rate=_expect_float(
            rl_raw, "learning_rate", 3.0e-4
        ),
        batch_size=_expect_int(rl_raw, "batch_size", 32),
        buffer_size=_expect_int(rl_raw, "buffer_size", 100_000),
        learning_starts=_expect_int(rl_raw, "learning_starts", 8),
        learning_steps=_expect_int(rl_raw, "learning_steps", 32),
        reward_window=_expect_int(rl_raw, "reward_window", 2),
        net_arch=_expect_net_arch(rl_raw, "net_arch", (64, 64)),
        replay_buffer=_expect_bool(rl_raw, "replay_buffer", True),
        device=device,
        train=_expect_bool(rl_raw, "train", True),
        model_file=model_file,
    )

    return OptimizationConfig(
        islands=_expect_positive_int(raw, "islands", 1),
        population_size=_expect_positive_int(raw, "population_size", 8),
        generations=_expect_positive_int(raw, "generations", 1),
        algorithm=str(raw.get("algorithm", "de")),
        rl=rl,
        differential_weight=float(raw.get("differential_weight", 0.8)),
        crossover_rate=float(raw.get("crossover_rate", 0.9)),
        topology=str(raw.get("topology", "fully_connected")),
        seed=_expect_optional_seed(raw),
        initial_population_file=_expect_optional_population_path(
            raw, base_dir
        ),
        migrant_handling=str(raw.get("migrant_handling", "preserve")),
    )


def _expect_bool(
    raw: dict[str, Any], name: str, default: bool
) -> bool:
    """Read a strict TOML boolean and reject integers and strings.

    TOML has a native boolean type. Accepting ``1`` or ``"true"`` here
    would hide a typo and change the meaning of a run checkpoint, so the
    RL table gets a strict parser.
    """
    value = raw.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"'optimization.rl.{name}' must be a boolean")
    return value


def _expect_float(
    raw: dict[str, Any], name: str, default: float
) -> float:
    """Read a finite numeric value without accepting booleans."""
    value = raw.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"'optimization.rl.{name}' must be a number"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(
            f"'optimization.rl.{name}' must be finite"
        )
    return number


def _expect_int(
    raw: dict[str, Any], name: str, default: int
) -> int:
    """Read an integer field and reject floats, strings and booleans."""
    value = raw.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"'optimization.rl.{name}' must be an integer"
        )
    return value


def _expect_net_arch(
    raw: dict[str, Any], name: str, default: tuple[int, ...]
) -> tuple[int, ...]:
    """Read the hidden-layer sizes as a TOML array of positive ints."""
    value = raw.get(name, list(default))
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"'optimization.rl.{name}' must be a list or tuple of "
            "positive integers"
        )
    entries: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ValueError(
                f"'optimization.rl.{name}' entries must be positive "
                "integers"
            )
        entries.append(item)
    return tuple(entries)


def _expect_optional_model_path(
    raw: dict[str, Any], base_dir: Path
) -> str | None:
    """Resolve an optional warm-start policy path relative to the config."""
    value = raw.get("model_file")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(
            "'optimization.rl.model_file' must be a non-empty string"
        )
    return str(_resolve_path(base_dir, value).resolve())


def _expect_optional_seed(raw: dict[str, Any]) -> int | None:
    value = raw.get("seed")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("'optimization.seed' must be an integer")
    return value


def _expect_optional_population_path(
    raw: dict[str, Any], base_dir: Path
) -> str | None:
    value = raw.get("initial_population_file")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(
            "'optimization.initial_population_file' must be a non-empty string"
        )
    return str(_resolve_path(base_dir, value).resolve())


def _parse_candidates(raw: Any) -> list[Candidate]:
    if not isinstance(raw, list):
        raise ValueError("'candidate' must be an array of TOML tables")
    candidates: list[Candidate] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError("each candidate must be a TOML table")
        parameters = item.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("'candidate.parameters' must be a table")
        candidates.append(
            Candidate(
                id=str(item.get("id", f"candidate-{index}")),
                parameters={
                    str(key): float(value) for key, value in parameters.items()
                },
            )
        )
    return candidates


def _expect_table(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be a TOML table")
    return value


def _expect_optional_table(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"'{name}' must be a TOML table")
    return value


def _expect_str(raw: dict[str, Any], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"'{name}' must be a non-empty string")
    return value


def _expect_positive_int(raw: dict[str, Any], name: str, default: int) -> int:
    value = int(raw.get(name, default))
    if value < 1:
        raise ValueError(f"'{name}' must be at least one")
    return value


def _resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def _validate_scratch_template(value: str) -> None:
    if not Template(value).is_valid():
        raise ValueError(
            "'run.scratch_directory' contains an invalid environment "
            "variable placeholder"
        )


def _resolve_scratch_template(
    value: str,
    base_dir: Path,
    environment: Mapping[str, str] | None = None,
) -> Path:
    template = Template(value)
    _validate_scratch_template(value)
    variables = template.get_identifiers()
    values = os.environ if environment is None else environment
    for name in variables:
        if not values.get(name):
            raise ValueError(
                f"run.scratch_directory requires non-empty environment "
                f"variable '{name}'"
            )
    expanded = template.substitute(values)
    return _resolve_path(base_dir, expanded)
