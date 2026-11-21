r"""Benchmark the DE and off-policy RL island controllers on ``quadratic``.

The built-in quadratic case is cheap enough to compare controller
overhead and optimization progress without a CFD allocation. Every run
uses the same evaluation budget per island, ``population_size *
(generations + 1)``, so the comparison is about how the budget is spent,
not about who got more evaluations.

Suggested invocations::

    # Validate the script with a tiny budget (writes no documentation).
    python scripts/rl_benchmark.py --smoke

    # Full benchmark used for ``doc/rl-benchmark.md``.
    python scripts/rl_benchmark.py \\
        --work-dir /scratch/$USER/rl-benchmark

The script writes one TOML configuration per run, calls
:func:`hydroflow_opt.config.load_config` and
:func:`hydroflow_opt.runner.run_optimization` in-process, then reads the
persisted artifacts. It deliberately uses only the standard library and
the package's existing dependencies.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hydroflow_opt.config import FlowOptConfig, load_config
from hydroflow_opt.runner import RunSummary, run_optimization

DEFAULT_SEED = 42
DEFAULT_TARGET = 0.01
DEFAULT_RUNS = "de,rl,de_double"
SUPPORTED_RUNS = ("de", "rl", "rl_dqn", "de_double")

# Resources that keep all islands of the benchmark runnable on one node.
RESOURCES = {
    "available_cpus": 2,
    "concurrent_evaluations": 2,
    "mpi_ranks": 1,
    "threads_per_rank": 1,
}

# Small RL learner settings so a generation costs milliseconds, not a
# minute. The point is to exercise the controller, not to train a policy
# that could compete with a long CFD run.
RL_SETTINGS = {
    "batch_size": 2,
    "buffer_size": 1000,
    "learning_starts": 1,
    "learning_steps": 2,
    "reward_window": 1,
    "net_arch": [16, 16],
}


@dataclass(frozen=True)
class RunSpec:
    """One benchmark row before it is materialized as a TOML file.

    Attributes:
        name: Short identifier used for the run directory and the table.
        policy: ``"DE"`` for a plain run, otherwise SAC, TD3 or DQN.
        islands: Number of pygmo islands.
        population_size: Individuals per island.
        generations: Evolved generations after the initial population.
    """

    name: str
    policy: str
    islands: int
    population_size: int
    generations: int

    @property
    def algorithm(self) -> str:
        """Return the ``optimization.algorithm`` value for this run."""
        return "de" if self.policy.upper() == "DE" else "rl"

    @property
    def budget(self) -> int:
        """Return the evaluations per island, initial population included."""
        return self.population_size * (self.generations + 1)


def run_specs(*, smoke: bool) -> dict[str, RunSpec]:
    """Return the supported run specifications keyed by name.

    The full benchmark keeps the per-island budget at 60 for every run:
    ``de`` and ``rl`` evaluate five individuals over eleven
    generations, while ``de_double`` evaluates ten individuals over five
    generations. The smoke variant shrinks every run to one island, five
    individuals and one generation.
    """
    if smoke:
        return {
            name: RunSpec(name, policy, 1, 5, 1)
            for name, policy in (
                ("de", "DE"),
                ("rl", "SAC"),
                ("rl_dqn", "DQN"),
                ("de_double", "DE"),
            )
        }
    return {
        "de": RunSpec("de", "DE", 2, 5, 11),
        "rl": RunSpec("rl", "SAC", 2, 5, 11),
        "rl_dqn": RunSpec("rl_dqn", "DQN", 2, 5, 11),
        "de_double": RunSpec("de_double", "DE", 2, 10, 5),
    }


def _toml_string(value: str | Path) -> str:
    """Return a TOML basic string, using JSON's compatible escaping."""
    return json.dumps(str(value))


def write_config(spec: RunSpec, work_dir: Path, seed: int) -> Path:
    """Write a fresh TOML configuration for *spec* and return its path.

    The run and scratch directories live below ``work_dir/runs/<name>``.
    They are removed first so a rerun never resumes an older checkpoint
    or reuses cached evaluation outcomes.
    """
    run_root = work_dir / "runs" / spec.name
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True)
    run_dir = run_root / "run"
    scratch_dir = run_root / "scratch"

    lines = [
        "[run]",
        f"directory = {_toml_string(run_dir)}",
        f"scratch_directory = {_toml_string(scratch_dir)}",
        "",
        "[case]",
        'name = "quadratic"',
        "",
        "[resources]",
        *(f"{key} = {value}" for key, value in RESOURCES.items()),
        "",
        "[optimization]",
        f"islands = {spec.islands}",
        f"population_size = {spec.population_size}",
        f"generations = {spec.generations}",
        f"seed = {seed}",
        f'algorithm = "{spec.algorithm}"',
    ]
    if spec.algorithm == "rl":
        lines += [
            "",
            "[optimization.rl]",
            f'policy = "{spec.policy}"',
            *(
                f"{key} = {_toml_string(value)}"
                if isinstance(value, str)
                else f"{key} = {value}"
                for key, value in RL_SETTINGS.items()
            ),
        ]

    config_path = run_root / "config.toml"
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path


def run_one(
    spec: RunSpec, work_dir: Path, seed: int, target: float
) -> dict[str, Any]:
    """Execute one benchmark configuration and collect its measurements.

    The optimization runs in this process, so the wall-clock time covers
    configuration loading, population initialization, every generation
    and the final artifact writes.
    """
    config_path = write_config(spec, work_dir, seed)
    config = load_config(config_path)
    started = time.perf_counter()
    summary = run_optimization(config, config_path=config_path)
    elapsed = time.perf_counter() - started
    return read_results(config, spec, target, elapsed, summary)


def read_results(
    config: FlowOptConfig,
    spec: RunSpec,
    target: float,
    elapsed: float,
    summary: RunSummary,
) -> dict[str, Any]:
    """Read the persisted artifacts of a finished optimization run.

    Returns a JSON-safe record with the overall champion, the first
    generation that reached *target* and the evaluation count at that
    point. ``candidates_to_target`` is ``None`` when the target was never
    reached.
    """
    run_dir = config.run_dir
    champions = json.loads(
        (run_dir / "optimization" / "champions.json").read_text(
            encoding="utf-8"
        )
    )
    best_objective = float(champions["overall"]["f"][0])

    history_path = run_dir / "optimization" / "history.jsonl"
    history = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    generation, candidates = _first_target_hit(history, spec, target)

    persisted = json.loads(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    return {
        "run": spec.name,
        "policy": spec.policy,
        "algorithm": spec.algorithm,
        "islands": spec.islands,
        "population_size": spec.population_size,
        "generations": spec.generations,
        "budget_per_island": spec.budget,
        "best_objective": best_objective,
        "target": target,
        "target_generation": generation,
        "candidates_to_target": candidates,
        "wall_clock_seconds": round(elapsed, 3),
        "total": int(persisted["total"]),
        "succeeded": int(persisted["succeeded"]),
        "failed": int(persisted["failed"]),
        "results_path": str(summary.results_path),
        "run_dir": str(run_dir),
    }


def _first_target_hit(
    history: list[dict[str, Any]], spec: RunSpec, target: float
) -> tuple[int | None, int | None]:
    """Return the first generation and its evaluation count reaching target.

    Each history entry stores the champion of every island after one
    completed generation. The initial population is not part of the
    history, so generation ``g`` has spent ``islands * population_size *
    (g + 1)`` evaluations in total.
    """
    for entry in sorted(history, key=lambda item: int(item["generation"])):
        generation = int(entry["generation"])
        best = min(float(champion["f"][0]) for champion in entry["champions"])
        if best <= target:
            return generation, _count(spec, generation)
    return None, None


def _count(spec: RunSpec, generation: int) -> int:
    """Return total evaluations across all islands up to *generation*."""
    return spec.islands * spec.population_size * (generation + 1)


def format_table(records: list[dict[str, Any]]) -> str:
    """Render the benchmark records as a GitHub-flavored Markdown table."""
    lines = [
        "| run | policy | pop | gens | best objective | "
        "candidates to target | wall-clock (s) | succeeded/failed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        candidates = record["candidates_to_target"]
        lines.append(
            "| {run} | {policy} | {pop} | {gens} | {best:.6g} | "
            "{target!s} | {wall:.2f} | {ok}/{failed} |".format(
                run=record["run"],
                policy=record["policy"],
                pop=record["population_size"],
                gens=record["generations"],
                best=record["best_objective"],
                target="—" if candidates is None else candidates,
                wall=record["wall_clock_seconds"],
                ok=record["succeeded"],
                failed=record["failed"],
            )
        )
    return "\n".join(lines)


def write_summary(
    work_dir: Path,
    records: list[dict[str, Any]],
    *,
    seed: int,
    target: float,
    smoke: bool,
) -> Path:
    """Write the reusable JSON summary below *work_dir*."""
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "target": target,
        "smoke": smoke,
        "runs": records,
    }
    path = work_dir / "summary.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _prepare_work_dir(raw: str | None, *, force: bool) -> Path:
    """Create a fresh work directory or fail before deleting anything.

    An explicitly supplied directory must be absent or empty. ``--force``
    removes a non-empty directory, which is convenient when rerunning a
    smoke test with the same path. Smoke mode passes ``force`` because
    the caller explicitly asked for a throwaway validation run.
    """
    if raw is None:
        return Path(tempfile.mkdtemp(prefix="hydroflow-opt-rl-benchmark-"))
    path = Path(raw).expanduser().resolve()
    if path.exists():
        if not path.is_dir():
            raise SystemExit(f"work directory is not a directory: {path}")
        if any(path.iterdir()):
            if not force:
                raise SystemExit(
                    f"work directory is not empty: {path}\n"
                    "remove it or pass --force to delete its contents"
                )
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        help=(
            "fresh directory for configs, run directories and summary.json; "
            "defaults to a new temporary directory"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="optimization seed"
    )
    parser.add_argument(
        "--target",
        type=float,
        default=DEFAULT_TARGET,
        help="objective used for the candidates-to-target column",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one island, five individuals, one generation per run",
    )
    parser.add_argument(
        "--runs",
        default=DEFAULT_RUNS,
        help=f"comma-separated runs from: {', '.join(SUPPORTED_RUNS)}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "delete a non-empty --work-dir before running (smoke mode "
            "always recreates it)"
        ),
    )
    args = parser.parse_args(argv)

    args.runs = [name.strip() for name in args.runs.split(",") if name]
    unknown = sorted(set(args.runs) - set(SUPPORTED_RUNS))
    if unknown:
        parser.error(
            f"unknown run(s): {', '.join(unknown)}; "
            f"choose from {', '.join(SUPPORTED_RUNS)}"
        )
    if not args.runs:
        parser.error("--runs must select at least one run")
    if args.seed < 0 or args.seed > 0xFFFFFFFF:
        parser.error("--seed must be an unsigned 32-bit integer")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the selected benchmarks, print the table and write the summary."""
    args = parse_args(argv)
    # Repeated smoke tests reuse the same scratch path, so smoke mode
    # recreates that throwaway directory. The full benchmark never
    # deletes a non-empty directory unless the caller passes --force.
    work_dir = _prepare_work_dir(args.work_dir, force=args.force or args.smoke)
    specs = run_specs(smoke=args.smoke)

    records: list[dict[str, Any]] = []
    for name in args.runs:
        spec = specs[name]
        print(
            f"[benchmark] {spec.name}: policy={spec.policy} "
            f"islands={spec.islands} pop={spec.population_size} "
            f"gens={spec.generations} budget={spec.budget}",
            file=sys.stderr,
            flush=True,
        )
        records.append(run_one(spec, work_dir, args.seed, args.target))

    table = format_table(records)
    print(table)
    summary_path = write_summary(
        work_dir, records, seed=args.seed, target=args.target, smoke=args.smoke
    )
    print(f"\nJSON summary: {summary_path}")
    if args.smoke:
        print("Smoke mode: results are only for validating this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
