import shutil
from os.path import isdir

import gymnasium as gym
import numpy as np
import pytest
from pettingzoo import ParallelEnv

from sample_factory.algo.utils.context import reset_global_context
from sample_factory.algo.utils.misc import ExperimentStatus
from sample_factory.envs.pettingzoo_envs import PettingZooParallelEnv
from sample_factory.train import run_rl
from sample_factory.utils.utils import log
from sf_examples.train_pettingzoo_env import make_pettingzoo_env, parse_custom_args, register_custom_components
from tests.envs.utils import eval_env_performance
from tests.export_onnx_utils import check_export_onnx
from tests.utils import clean_test_dir


class TestPettingZooEnv:
    @pytest.fixture(scope="class", autouse=True)
    def register_pettingzoo_fixture(self):
        register_custom_components()
        yield  # this is where the actual test happens
        reset_global_context()

    # noinspection PyUnusedLocal
    @staticmethod
    def make_env(env_config):
        return make_pettingzoo_env("tictactoe_v3", cfg=parse_custom_args(argv=["--algo=APPO", "--env=tictactoe_v3"]))

    def test_pettingzoo_performance(self):
        eval_env_performance(self.make_env, "pettingzoo")

    @staticmethod
    def _run_test_env(
        env: str = "tictactoe_v3",
        num_workers: int = 2,
        train_steps: int = 512,
        batched_sampling: bool = False,
        serial_mode: bool = True,
        async_rl: bool = False,
        batch_size: int = 256,
    ):
        log.debug(f"Testing with parameters {locals()}...")
        assert train_steps > batch_size, "We need sufficient number of steps to accumulate at least one batch"

        experiment_name = "test_" + env

        def parse_args(evaluation: bool = False):
            cfg = parse_custom_args(
                argv=["--algo=APPO", f"--env={env}", f"--experiment={experiment_name}"], evaluation=evaluation
            )
            cfg.serial_mode = serial_mode
            cfg.async_rl = async_rl
            cfg.batched_sampling = batched_sampling
            cfg.num_workers = num_workers
            cfg.train_for_env_steps = train_steps
            cfg.batch_size = batch_size
            cfg.decorrelate_envs_on_one_worker = False
            cfg.seed = 0
            cfg.device = "cpu"
            cfg.eval_deterministic = True
            return cfg

        cfg = parse_args(env)
        directory = clean_test_dir(cfg)
        status = run_rl(cfg)
        assert status == ExperimentStatus.SUCCESS
        assert isdir(directory)

        try:
            cfg = parse_args(evaluation=True)
            check_export_onnx(cfg)
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    @pytest.mark.parametrize("batched_sampling", [False, True])
    def test_basic_envs(self, batched_sampling):
        self._run_test_env(batched_sampling=batched_sampling)


class _AgentLeavesEarlyEnv(ParallelEnv):
    """Two agents, "b" terminates on the first step and is removed from the env, "a" terminates on the third step."""

    metadata = {"name": "agent_leaves_early"}
    render_mode = None

    def __init__(self):
        self.possible_agents = ["a", "b"]
        self.agents = []

    def observation_space(self, agent):
        return gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def action_space(self, agent):
        return gym.spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        self.num_steps = 0
        return {a: np.zeros(2, np.float32) for a in self.agents}, {a: {} for a in self.agents}

    def step(self, actions):
        self.num_steps += 1
        obs = {a: np.full(2, self.num_steps / 10, np.float32) for a in self.agents}
        rewards = {a: 1.0 if a == "b" else 0.5 for a in self.agents}
        terminations = {a: a == "b" or self.num_steps == 3 for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}
        self.agents = [a for a in self.agents if not terminations[a]]
        return obs, rewards, terminations, truncations, infos


def test_parallel_env_agent_leaves_early():
    env = PettingZooParallelEnv(_AgentLeavesEarlyEnv())
    env.reset()

    # "b" leaves the episode: its last reward and termination are passed through
    _, rewards, terminations, truncations, infos = env.step([0, 0])
    assert rewards == [0.5, 1.0]
    assert terminations == [False, True]
    assert truncations == [False, False]
    assert infos[1].get("is_active", True)

    # "b" is no longer in the env: it is inactive, keeps its last observation and gets a zero reward
    # and no new episode boundary
    obs, rewards, terminations, truncations, infos = env.step([0, 0])
    np.testing.assert_array_equal(obs[1], np.full(2, 0.1, np.float32))
    assert rewards == [0.5, 0.0]
    assert terminations == [False, False]
    assert truncations == [False, False]
    assert not infos[1]["is_active"]

    # "a" ends the episode, the env resets and "b" is active again
    _, rewards, terminations, truncations, infos = env.step([0, 0])
    assert rewards == [0.5, 0.0]
    assert terminations == [True, False]
    assert truncations == [False, False]
    assert infos[1].get("is_active", True)
