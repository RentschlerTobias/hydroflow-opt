"""Unit tests for the off-policy island meta-controller components."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hydroflow_opt.rl import islands

# The RL extra is optional. Tests that only exercise pure statistics
# must still run without Gymnasium or Stable-Baselines3.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def env_module():
    pytest.importorskip("gymnasium")
    import hydroflow_opt.rl.env as module

    return module


@pytest.fixture
def controller_module():
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    import hydroflow_opt.rl.controller as module

    return module


def state(x, f):
    return {"x": x, "f": f}


def test_action_presets_are_valid(env_module):
    assert len(env_module.ACTION_PRESETS) == 8
    expected = [
        (0.5, 0.9, 2),
        (0.7, 0.9, 2),
        (0.9, 0.9, 2),
        (0.5, 0.5, 7),
        (0.7, 0.7, 7),
        (0.5, 0.9, 6),
        (0.8, 0.3, 8),
        (0.6, 1.0, 10),
    ]
    for action, values in zip(
        env_module.ACTION_PRESETS, expected, strict=True
    ):
        assert 0.0 <= action.f <= 1.0
        assert 0.0 <= action.cr <= 1.0
        assert 1 <= action.variant <= 10
        assert (action.f, action.cr, action.variant) == values
        assert action.label


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ((-1.0, -1.0, -1.0), (0.0, 0.0, 1)),
        ((1.0, 1.0, 1.0), (1.0, 1.0, 10)),
        ((0.0, 0.0, 0.0), (0.5, 0.5, 5)),
        ((-5.0, 5.0, 5.0), (0.0, 1.0, 10)),
    ],
)
def test_decode_continuous_action_maps_corners(env_module, action, expected):
    decoded = env_module.decode_continuous_action(action)
    assert (decoded.f, decoded.cr, decoded.variant) == expected


def test_decode_continuous_action_rejects_bad_input(env_module):
    with pytest.raises(ValueError):
        env_module.decode_continuous_action([0.0, 0.0])
    with pytest.raises(ValueError):
        env_module.decode_continuous_action([0.0, 0.0, math.nan])


def test_island_control_env_spaces_and_step(env_module):
    continuous = env_module.IslandControlEnv()
    assert continuous.observation_space.shape == (6,)
    assert continuous.action_space.shape == (3,)

    obs, info = continuous.reset()
    np.testing.assert_array_equal(obs, np.zeros(6, dtype=np.float32))
    assert info == {}

    obs, info = continuous.reset(
        options={"observation": [2.0, -2.0, 0.5, 0.0, 0.0, 0.0]}
    )
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    assert obs.dtype == np.float32

    next_obs, reward, terminated, truncated, info = continuous.step(
        np.ones(3, dtype=np.float32)
    )
    assert reward == 0.0
    assert terminated is True
    assert truncated is False
    assert next_obs.shape == (6,)
    assert "action" in info

    discrete = env_module.IslandControlEnv(action_mode="discrete")
    assert discrete.action_space.n == 8

    with pytest.raises(ValueError):
        env_module.IslandControlEnv(action_mode="other")
    with pytest.raises(ValueError):
        continuous.reset(options={"observation": [0.0, 0.0]})


def test_island_fitness_statistics():
    sample = state([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], [[3.0], [1.0], [2.0]])
    assert islands.island_best(sample) == 1.0
    best, mean, std = islands.island_fitness_stats(sample)
    assert best == 1.0
    assert mean == 2.0
    assert std == pytest.approx(math.sqrt(2.0 / 3.0))


def test_island_statistics_reject_empty_or_nonfinite():
    with pytest.raises(ValueError):
        islands.island_best(state([], []))
    with pytest.raises(ValueError):
        islands.island_best(state([[0.0]], [[math.nan]]))


def test_normalized_diversity_is_bounded_and_deterministic():
    corners = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert islands.normalized_diversity(
        corners, [0, 0], [1, 1]
    ) == pytest.approx(1.0)

    identical = np.zeros((5, 3))
    assert islands.normalized_diversity(identical, [-1] * 3, [1] * 3) == 0.0
    assert islands.normalized_diversity(corners[:1], [0, 0], [1, 1]) == 0.0

    many = np.linspace(0.0, 1.0, 200 * 4).reshape(200, 4)
    first = islands.normalized_diversity(many, [0] * 4, [1] * 4)
    second = islands.normalized_diversity(many, [0] * 4, [1] * 4)
    assert first == second
    assert 0.0 <= first <= 1.0

    with pytest.raises(ValueError):
        islands.normalized_diversity([[1.5, 0.0]], [0, 0], [1, 1])


def test_stagnation_update():
    assert islands.stagnation_update(10.0, 9.0, 3) == 0
    assert islands.stagnation_update(10.0, 10.0, 3) == 4
    assert (
        islands.stagnation_update(
            10.0, 9.9999999999, 3, tolerance=1e-12
        )
        == 0
    )
    assert islands.stagnation_update(3.0e-12, 0.0, 0) == 0
    assert islands.stagnation_update(1.0e-14, 0.0, 0) == 1


def test_progress_reward_positive_for_negative_objectives():
    improved = islands.progress_reward(-4.0e5, -4.1e5)
    worsened = islands.progress_reward(-4.0e5, -3.9e5)
    assert improved > 0.0
    assert worsened < 0.0


def test_progress_reward_for_positive_objectives_and_penalty():
    assert islands.progress_reward(100.0, 50.0) > 0.0
    assert islands.progress_reward(50.0, 100.0) < 0.0
    assert islands.progress_reward(100.0, 1.0e12) == -islands.REWARD_CLIP
    assert islands.progress_reward(math.nan, 1.0) == -islands.REWARD_CLIP
    assert (
        abs(islands.progress_reward(0.0, 1.0e12))
        <= islands.REWARD_CLIP
    )


def test_relative_advantage_centers_and_clips():
    assert islands.relative_advantage([1.0]) == [1.0]
    assert islands.relative_advantage([1.0, 3.0]) == [-1.0, 1.0]
    assert islands.relative_advantage([10.0, 10.0, 10.0]) == [0.0, 0.0, 0.0]
    assert islands.relative_advantage([math.nan]) == [-islands.REWARD_CLIP]


def test_fitness_scale():
    states = [
        state([[0.0]], [[-4.0e5]]),
        state([[1.0]], [[2.0e5]]),
    ]
    assert islands.fitness_scale(states) == pytest.approx(4.0e5)
    assert islands.fitness_scale([state([[0.0]], [[1.0e12]])]) == 1.0
    assert islands.fitness_scale([state([[0.0]], [[0.0]])]) == 1.0
    assert islands.fitness_scale(
        [
            state([[0.0]], [[math.nan]]),
            state([[0.0]], [[-8.0]]),
        ]
    ) == pytest.approx(8.0)
    assert islands.fitness_scale(
        [state([[0.0]], [[math.nan]])]
    ) == 1.0


def test_build_observation_shape_and_range():
    sample = state(
        [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]],
        [[-4.0e5], [-3.0e5], [-2.0e5]],
    )
    observation = islands.build_observation(
        sample,
        previous_best=-2.5e5,
        stagnation=1,
        generation=3,
        horizon=10,
        scale=4.0e5,
        lower_bounds=[0.0, 0.0],
        upper_bounds=[1.0, 1.0],
    )
    assert observation.shape == (6,)
    assert observation.dtype == np.float32
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)
    assert observation[3] > 0.0
    assert observation[4] == pytest.approx(0.1)
    assert observation[5] == pytest.approx(2.0 / 9.0)


def test_copy_elite_replaces_only_the_worst_when_better():
    source = state([[0.0, 0.0], [5.0, 5.0]], [[0.0], [5.0]])
    target = state([[1.0, 1.0], [2.0, 2.0]], [[3.0], [4.0]])
    result = islands.copy_elite(source, target)

    assert result["x"][1] == [0.0, 0.0]
    assert result["f"][1] == [0.0]
    assert result["x"][0] == [1.0, 1.0]
    assert target["x"] == [[1.0, 1.0], [2.0, 2.0]]

    worse_source = state([[9.0, 9.0]], [[9.0]])
    unchanged = islands.copy_elite(worse_source, target)
    assert unchanged == target

    with pytest.raises(ValueError):
        islands.copy_elite(
            state([[0.0]], [[0.0]]),
            target,
        )


def test_controller_config_validation(controller_module):
    config_type = controller_module.ControllerConfig
    config_type()
    config_type(policy="td3")
    config_type(policy="DQN")

    with pytest.raises(ValueError):
        config_type(policy="PPO")
    with pytest.raises(ValueError):
        config_type(batch_size=0)
    with pytest.raises(ValueError):
        config_type(buffer_size=4, batch_size=8)
    with pytest.raises(ValueError):
        config_type(net_arch=(8, 0))


def test_dqn_epsilon_and_discrete_space(tmp_path, controller_module):
    cfg = controller_module.ControllerConfig(
        policy="DQN",
        net_arch=(8, 8),
        batch_size=4,
        buffer_size=100,
        learning_starts=1,
        learning_steps=2,
    )
    env = controller_module.IslandControlEnv(action_mode="discrete")
    assert env.action_space.n == 8
    model, created = controller_module._load_or_create_model(
        cfg,
        env,
        tmp_path / "missing.zip",
        tmp_path / "missing.pkl",
        seed=0,
    )
    assert created is True
    assert hasattr(model, "replay_buffer")


def test_sac_controller_roundtrip(tmp_path, controller_module):
    cfg = controller_module.ControllerConfig(
        policy="SAC",
        net_arch=(8, 8),
        batch_size=4,
        buffer_size=100,
        learning_starts=1,
        learning_steps=2,
    )
    controller = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=0
    )
    observation = np.zeros(6, dtype=np.float32)

    for index in range(4):
        action = controller.act(observation, seed=index)
        assert action.shape == (3,)
        assert action.dtype == np.float32
        controller.record(observation, action, 1.0)

    assert controller.buffer_size() == 4
    assert controller.learn(seed=0) is True
    digest = controller.save()
    assert len(digest) == 64
    assert controller.weights_hash() == digest

    checkpoint = controller.checkpoint_state()
    assert checkpoint["schema_version"] == 1
    assert checkpoint["policy_id"] == "SAC"
    assert not Path(checkpoint["model_file"]).is_absolute()
    assert checkpoint["buffer_size"] == 4

    loaded = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=0, checkpoint_state=checkpoint
    )
    assert loaded.buffer_size() == 4
    assert loaded.act_calls == checkpoint["act_calls"]
    assert loaded.train_calls == checkpoint["train_calls"]
    assert loaded.checkpoint_state()["weights_hash"] == digest


def test_dqn_controller_roundtrip(tmp_path, controller_module):
    cfg = controller_module.ControllerConfig(
        policy="DQN",
        net_arch=(8, 8),
        batch_size=4,
        buffer_size=100,
        learning_starts=1,
        learning_steps=2,
    )
    controller = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=1
    )
    observation = np.zeros(6, dtype=np.float32)

    for index in range(4):
        action = controller.act(observation, seed=index)
        assert isinstance(action, int)
        assert 0 <= action < 8
        controller.record(observation, action, 0.5)

    assert controller.buffer_size() == 4
    assert controller.learn(seed=1) is True
    digest = controller.save()
    checkpoint = controller.checkpoint_state()
    assert checkpoint["policy_id"] == "DQN"

    loaded = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=1, checkpoint_state=checkpoint
    )
    assert loaded.buffer_size() == 4
    assert loaded.weights_hash() == digest


def test_sac_actions_are_deterministic_for_the_same_seed(
    tmp_path, controller_module
):
    cfg = controller_module.ControllerConfig(
        policy="SAC",
        net_arch=(8, 8),
        batch_size=4,
        buffer_size=100,
        learning_starts=1,
        learning_steps=2,
    )
    controller = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=0
    )
    observation = np.linspace(-1.0, 1.0, 6, dtype=np.float32)

    first = controller.act(observation, seed=7)
    second = controller.act(observation, seed=7)
    np.testing.assert_array_equal(first, second)


def test_td3_controller_smoke(tmp_path, controller_module):
    cfg = controller_module.ControllerConfig(
        policy="TD3",
        net_arch=(8, 8),
        batch_size=4,
        buffer_size=100,
        learning_starts=1,
        learning_steps=2,
    )
    controller = controller_module.RLController.load_or_create(
        cfg, tmp_path, seed=0
    )
    observation = np.zeros(6, dtype=np.float32)
    action = controller.act(observation, seed=0)
    assert action.shape == (3,)
    controller.record(observation, action, 0.0)
    simple = islands.relative_advantage([0.0])[0]
    assert simple == 0.0
