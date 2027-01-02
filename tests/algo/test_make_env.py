import gymnasium as gym
import numpy as np
import pytest
import torch

from sample_factory.algo.utils.make_env import BatchedVecEnv, SequentialVectorizeWrapper
from sample_factory.envs.env_utils import (
    RewardShapingInterface,
    TrainingInfoInterface,
    find_training_info_interface,
    set_reward_shaping,
    set_training_info,
)


class _Env(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        return np.zeros(2, np.float32), {}

    def step(self, action):
        return np.zeros(2, np.float32), 0.0, False, False, {}


class _TrainingInfoEnv(_Env, TrainingInfoInterface):
    def __init__(self):
        TrainingInfoInterface.__init__(self)


class _RewardShapingEnv(_Env, RewardShapingInterface):
    def __init__(self):
        self.reward_shaping = None

    def get_default_reward_shaping(self):
        return dict(alive=1.0)

    def set_reward_shaping(self, reward_shaping, agent_idx):
        self.reward_shaping = reward_shaping


def _vectorize(envs):
    # same wrapping as BatchedVectorEnvRunner with more than one env per split
    return SequentialVectorizeWrapper([BatchedVecEnv(env) for env in envs])


def test_vector_env_training_info_only():
    envs = [_TrainingInfoEnv() for _ in range(3)]
    vec = _vectorize(envs)

    set_training_info(find_training_info_interface(vec), dict(approx_total_training_steps=1000))
    assert [env.training_info for env in envs] == [dict(approx_total_training_steps=1000)] * 3


def test_vector_env_reward_shaping_only():
    envs = [_RewardShapingEnv() for _ in range(3)]
    vec = _vectorize(envs)

    set_reward_shaping(vec, dict(alive=2.0), slice(0, vec.num_agents))
    assert [env.reward_shaping for env in envs] == [dict(alive=2.0)] * 3
    assert vec.get_default_reward_shaping() == dict(alive=1.0)


def test_vector_env_interface_missing_in_some_envs():
    """An interface is used only if every env implements it."""
    training_info_envs = [_TrainingInfoEnv(), _Env(), _TrainingInfoEnv()]
    set_training_info(find_training_info_interface(_vectorize(training_info_envs)), dict(approx_total_training_steps=1))
    assert [getattr(env, "training_info", None) for env in training_info_envs] == [{}, None, {}]

    assert _vectorize([_RewardShapingEnv(), _Env(), _RewardShapingEnv()]).get_default_reward_shaping() is None


class _ScriptedRewardEnv(_Env):
    """Returns its rewards one by one, starting over after the last one."""

    def __init__(self, rewards):
        self.rewards = rewards
        self.num_steps = 0

    def step(self, action):
        reward = self.rewards[self.num_steps % len(self.rewards)]
        self.num_steps += 1
        return np.zeros(2, np.float32), reward, False, False, {}


@pytest.mark.parametrize(
    "rewards",
    [
        (0, 0.5, -0.25),  # e.g. MiniGrid: int zero on every step until the goal is reached
        (0.0, 0.5, -0.25),
        (False, 0.5, 2),
        (np.int64(0), np.float64(0.5), np.float32(-0.25)),
        (0, -1, 20),
    ],
)
def test_vector_env_rewards_are_not_truncated(rewards):
    num_envs = 3
    vec = _vectorize([_ScriptedRewardEnv(rewards) for _ in range(num_envs)])
    vec.reset()

    for expected in rewards:
        _, rew, *_ = vec.step(torch.zeros(num_envs, dtype=torch.int64))
        assert rew.tolist() == [float(expected)] * num_envs
