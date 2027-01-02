import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from sample_factory.envs.env_wrappers import MaxAndSkipEnv, PixelFormatChwWrapper, RecordingWrapper


class _FrameSequenceEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, shape=(2, 2, 3), dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, observations):
        self._observations = iter(observations)

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype), {}

    def step(self, action):
        return next(self._observations), 1.0, False, False, {}


@pytest.mark.parametrize("remaining, expected", [(1, 60), (2, 60), (3, 40), (4, 40)])
def test_max_and_skip_pools_only_current_frames_on_truncation(remaining, expected):
    # Bright frames from the first action must not leak into the final observation.
    frames = [np.full((2, 2, 3), value, dtype=np.uint8) for value in [255] * 4 + [60, 10, 40, 20]]
    env = MaxAndSkipEnv(gym.wrappers.TimeLimit(_FrameSequenceEnv(frames), max_episode_steps=4 + remaining), skip=4)
    env.reset()
    env.step(0)

    obs, reward, terminated, truncated, _ = env.step(1)

    np.testing.assert_array_equal(obs, np.full_like(frames[0], expected))
    assert reward == remaining
    assert truncated and not terminated


@pytest.mark.parametrize("remaining", [0, 1, 2])
def test_max_and_skip_handles_missing_final_frame(remaining):
    frames = [np.full((2, 2, 3), value, dtype=np.uint8) for value in [255] * 4 + [60, 10][:remaining]]
    env = MaxAndSkipEnv(gym.wrappers.TimeLimit(_FrameSequenceEnv(frames + [None]), max_episode_steps=5 + remaining))
    env.reset()
    env.step(0)

    obs, reward, terminated, truncated, _ = env.step(1)

    if remaining:
        np.testing.assert_array_equal(obs, frames[4])
    else:
        assert obs is None
    assert reward == remaining + 1
    assert truncated and not terminated


@pytest.mark.parametrize("missing_frame", [None, np.empty((0, 0, 3), dtype=np.uint8)])
def test_recording_wrapper_skips_missing_frames(tmp_path: Path, missing_frame):
    valid_frame = np.zeros((2, 2, 3), dtype=np.uint8)
    env = RecordingWrapper(_FrameSequenceEnv([missing_frame, valid_frame]), str(tmp_path), player_id=0)
    env.reset()

    env.step(0)

    episode_dir = tmp_path / "ep_000_p0"
    assert list(episode_dir.glob("*.png")) == []

    env.step(1)
    env.reset()

    completed_episode_dir = tmp_path / "ep_000_p0_r2.00"
    assert [path.name for path in completed_episode_dir.glob("*.png")] == ["00000.png"]
    assert json.loads((completed_episode_dir / "actions.json").read_text()) == [0, 1]


class _DictImageEnv(gym.Env):
    # one space object shared by all instances, keys not in sorted order
    observation_space = gym.spaces.Dict(
        [
            ("obs", gym.spaces.Box(0, 255, shape=(8, 6, 3), dtype=np.uint8)),
            ("measurements", gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)),
        ]
    )
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return dict(obs=np.zeros((8, 6, 3), dtype=np.uint8), measurements=np.zeros(2, dtype=np.float32)), {}


def test_pixel_format_chw_does_not_modify_the_wrapped_env_space():
    envs = [PixelFormatChwWrapper(_DictImageEnv()) for _ in range(2)]

    for env in envs:
        assert list(env.observation_space.keys()) == ["obs", "measurements"]
        assert env.observation_space["obs"] == gym.spaces.Box(0, 255, shape=(3, 8, 6), dtype=np.uint8)
        assert env.reset()[0]["obs"].shape == (3, 8, 6)
    assert _DictImageEnv.observation_space["obs"].shape == (8, 6, 3)
