"""Integration tests for the off-policy island meta-controller runner."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path

import pytest

import hydroflow_opt.runner as runner
from hydroflow_opt import load_config
from hydroflow_opt.runner import resume_optimization, run_optimization


class InMemoryBackend:
    """Deterministic quadratic backend, matching the existing test helper."""

    def evaluate(self, candidate, context=None):
        from hydroflow_opt import EvaluationResult

        objective = sum(value**2 for value in candidate.parameters.values())
        return EvaluationResult.success(candidate.id, objective)


def write_config(tmp_path, *, concurrent=1, name="run"):
    config_path = tmp_path / f"{name}.toml"
    config_path.write_text(
        f"""[run]
directory = "{name}"
scratch_directory = "{name}-scratch"

[case]
name = "quadratic"

[resources]
available_cpus = {concurrent}
concurrent_evaluations = {concurrent}
mpi_ranks = 1
threads_per_rank = 1

[[candidate]]
id = "a"
[candidate.parameters]
x = 3.0
y = 4.0
""",
        encoding="utf-8",
    )
    return config_path


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def add_optimization(
    config_path,
    *,
    islands=1,
    population_size=5,
    generations=1,
    seed=123,
    algorithm="de",
    rl=None,
):
    lines = [
        "",
        "[optimization]",
        f"islands = {islands}",
        f"population_size = {population_size}",
        f"generations = {generations}",
        f"seed = {seed}",
        f'algorithm = "{algorithm}"',
    ]
    if rl is not None:
        lines.extend(["", "[optimization.rl]"])
        lines.extend(
            f"{key} = {_toml_value(value)}" for key, value in rl.items()
        )
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def tiny_rl(**overrides):
    config = {
        "policy": "SAC",
        "net_arch": (8, 8),
        "batch_size": 4,
        "buffer_size": 100,
        "learning_starts": 1,
        "learning_steps": 1,
        "reward_window": 1,
    }
    config.update(overrides)
    return config


def require_rl():
    pytest.importorskip("pygmo")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("torch")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def interrupt_run(config_path, monkeypatch):
    """Run a config and abort after generation one is checkpointed.

    The monkeypatch must be scoped to the first run: the following
    resume is exactly what the test wants to observe, and leaving the
    hook active would abort it again.
    """
    original_save = runner._save_checkpoint

    def save_then_interrupt(run_dir, checkpoint):
        original_save(run_dir, checkpoint)
        history = checkpoint.get("history", [])
        if history and history[-1]["generation"] == 1:
            raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_save_checkpoint", save_then_interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            run_optimization(load_config(config_path))


def test_config_parses_rl_settings(tmp_path):
    config_path = write_config(tmp_path)
    add_optimization(
        config_path,
        algorithm="rl",
        rl={
            **tiny_rl(policy="sac"),
            "model_file": "warm-start.zip",
        },
    )
    config = load_config(config_path)
    optimization = config.optimization
    assert optimization is not None
    assert optimization.algorithm == "rl"
    assert optimization.rl.policy == "SAC"
    assert optimization.rl.batch_size == 4
    assert optimization.rl.buffer_size == 100
    assert optimization.rl.learning_starts == 1
    assert optimization.rl.learning_steps == 1
    assert optimization.rl.reward_window == 1
    assert optimization.rl.net_arch == (8, 8)
    assert optimization.rl.model_file == str(
        (tmp_path / "warm-start.zip").resolve()
    )


def test_config_de_defaults(tmp_path):
    config_path = write_config(tmp_path)
    add_optimization(config_path)
    config = load_config(config_path)
    optimization = config.optimization
    assert optimization is not None
    assert optimization.algorithm == "de"
    assert optimization.rl.policy == "SAC"
    assert optimization.rl.batch_size == 32
    assert optimization.rl.buffer_size == 100_000
    assert optimization.rl.reward_window == 2
    assert optimization.rl.net_arch == (64, 64)


def test_config_rejects_mixed_algorithm(tmp_path):
    config_path = write_config(tmp_path)
    add_optimization(config_path, algorithm="mixed")
    with pytest.raises(ValueError, match="must be 'de' or 'rl'"):
        load_config(config_path)


def test_config_rejects_invalid_policy(tmp_path):
    config_path = write_config(tmp_path)
    add_optimization(
        config_path,
        algorithm="rl",
        rl=tiny_rl(policy="PPO"),
    )
    with pytest.raises(ValueError, match="SAC, TD3 or DQN"):
        load_config(config_path)


def test_config_rejects_small_buffer(tmp_path):
    config_path = write_config(tmp_path)
    add_optimization(
        config_path,
        algorithm="rl",
        rl=tiny_rl(batch_size=8, buffer_size=4),
    )
    with pytest.raises(ValueError, match="buffer_size"):
        load_config(config_path)


def test_rl_run_records_actions_and_provenance(tmp_path):
    require_rl()
    config_path = write_config(tmp_path, concurrent=2)
    add_optimization(
        config_path,
        islands=2,
        generations=2,
        algorithm="rl",
        rl=tiny_rl(),
    )
    summary = run_optimization(
        load_config(config_path), backend=InMemoryBackend()
    )
    assert summary.total == 30

    run_dir = tmp_path / "run"
    checkpoint = read_json(run_dir / "optimization" / "checkpoint.json")
    rl_state = checkpoint["rl"]
    assert len(rl_state["actions"]) == 4
    assert rl_state["weights_hash"]
    assert (run_dir / "optimization" / "rl" / "policy.zip").exists()

    for entry in rl_state["actions"]:
        assert entry["island"] in {0, 1}
        assert entry["generation"] in {1, 2}
        assert len(entry["observation"]) == 6
        assert 0.0 <= entry["de_action"]["f"] <= 1.0
        assert 0.0 <= entry["de_action"]["cr"] <= 1.0
        assert 1 <= entry["de_action"]["variant"] <= 10
        assert math.isfinite(entry["reward"])
        assert math.isfinite(entry["reward_raw"])
        assert math.isfinite(entry["f_before"])
        assert math.isfinite(entry["f_after"])

    manifest = read_json(run_dir / "manifest.json")
    provenance = manifest["provenance"][-1]
    assert provenance["rl"]["policy"] == "SAC"
    assert "stable_baselines3" in provenance["rl"]
    assert "gymnasium" in provenance["rl"]
    assert "torch" in provenance["rl"]

    actions_path = run_dir / "optimization" / "rl" / "actions.json"
    actions = read_json(actions_path)
    assert actions["schema_version"] == 1
    assert len(actions["actions"]) == 4

    results = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text().splitlines()
    ]
    assert all(math.isfinite(item["objective"]) for item in results)


def test_rl_dqn_run_uses_discrete_presets(tmp_path):
    require_rl()
    config_path = write_config(tmp_path)
    add_optimization(
        config_path,
        islands=1,
        generations=1,
        algorithm="rl",
        rl=tiny_rl(policy="DQN"),
    )
    summary = run_optimization(
        load_config(config_path), backend=InMemoryBackend()
    )
    assert summary.total == 10

    checkpoint = read_json(
        tmp_path / "run" / "optimization" / "checkpoint.json"
    )
    actions = checkpoint["rl"]["actions"]
    assert len(actions) == 1
    assert isinstance(actions[0]["action"], int)
    assert 0 <= actions[0]["action"] < 8
    assert 0.0 <= actions[0]["de_action"]["f"] <= 1.0


def test_de_run_has_no_rl_state_or_provenance(tmp_path):
    pytest.importorskip("pygmo")
    config_path = write_config(tmp_path)
    add_optimization(config_path)
    run_optimization(load_config(config_path), backend=InMemoryBackend())

    run_dir = tmp_path / "run"
    manifest = read_json(run_dir / "manifest.json")
    assert "rl" not in manifest["provenance"][-1]
    assert not (run_dir / "optimization" / "rl" / "actions.json").exists()
    checkpoint = read_json(run_dir / "optimization" / "checkpoint.json")
    assert "rl" not in checkpoint


def test_rl_resume_matches_uninterrupted_reference(tmp_path, monkeypatch):
    require_rl()
    interrupted_path = write_config(tmp_path, concurrent=2, name="interrupted")
    reference_path = write_config(tmp_path, concurrent=2, name="reference")
    for path in (interrupted_path, reference_path):
        add_optimization(
            path,
            islands=2,
            generations=2,
            algorithm="rl",
            rl=tiny_rl(),
        )

    interrupt_run(interrupted_path, monkeypatch)

    resumed = resume_optimization(tmp_path / "interrupted")
    reference = run_optimization(load_config(reference_path))
    assert resumed.total == reference.total == 30

    interrupted_dir = tmp_path / "interrupted" / "optimization"
    reference_dir = tmp_path / "reference" / "optimization"
    assert read_json(
        interrupted_dir / "final-populations.json"
    ) == read_json(reference_dir / "final-populations.json")
    resumed_checkpoint = read_json(interrupted_dir / "checkpoint.json")
    reference_checkpoint = read_json(reference_dir / "checkpoint.json")
    assert (
        resumed_checkpoint["rl"]["actions"]
        == reference_checkpoint["rl"]["actions"]
    )


def test_rl_resume_recreates_missing_policy_files(tmp_path, monkeypatch):
    require_rl()
    config_path = write_config(tmp_path, concurrent=2)
    add_optimization(
        config_path,
        islands=2,
        generations=2,
        algorithm="rl",
        rl=tiny_rl(),
    )

    interrupt_run(config_path, monkeypatch)

    rl_dir = tmp_path / "run" / "optimization" / "rl"
    (rl_dir / "policy.zip").unlink()
    (rl_dir / "policy-buffer.pkl").unlink()

    with pytest.warns(RuntimeWarning, match="policy checkpoint"):
        resumed = resume_optimization(tmp_path / "run")
    assert resumed.total == 30
    assert (rl_dir / "policy.zip").exists()
    checkpoint = read_json(
        tmp_path / "run" / "optimization" / "checkpoint.json"
    )
    assert len(checkpoint["rl"]["actions"]) == 4
    assert checkpoint["rl"]["weights_hash"]


def test_rl_resume_rebuilds_missing_rl_state(tmp_path, monkeypatch):
    require_rl()
    config_path = write_config(tmp_path, concurrent=2)
    add_optimization(
        config_path,
        islands=2,
        generations=2,
        algorithm="rl",
        rl=tiny_rl(),
    )

    interrupt_run(config_path, monkeypatch)

    run_dir = tmp_path / "run"
    checkpoint_path = run_dir / "optimization" / "checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    checkpoint.pop("rl")
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    rl_dir = run_dir / "optimization" / "rl"
    (rl_dir / "policy.zip").unlink()
    (rl_dir / "policy-buffer.pkl").unlink()

    resumed = resume_optimization(run_dir)
    assert resumed.total == 30
    rebuilt = read_json(checkpoint_path)["rl"]
    assert len(rebuilt["actions"]) == 2
    assert len(rebuilt["island_best"]) == 2
    assert len(rebuilt["stagnation"]) == 2
    assert rebuilt["weights_hash"]


def test_validate_optimization_requires_rl_extra_only_for_rl(
    tmp_path, monkeypatch
):
    de_path = write_config(tmp_path, name="de")
    add_optimization(de_path, algorithm="de")
    rl_path = write_config(tmp_path, name="rl")
    add_optimization(rl_path, algorithm="rl", rl=tiny_rl())
    de_config = load_config(de_path)
    rl_config = load_config(rl_path)

    original_import = builtins.__import__

    def fail_optional(name, *args, **kwargs):
        if name in {"gymnasium", "stable_baselines3"}:
            raise ImportError(f"blocked {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_optional)

    runner._validate_optimization(de_config)
    with pytest.raises(RuntimeError, match=r"hydroflow-opt\[rl\]"):
        runner._validate_optimization(rl_config)
