import copy
from typing import List, Tuple

import pytest
import torch

from sample_factory.algo.learning.learner import Learner, LearningRateScheduler
from sample_factory.algo.sampling.sync_sampling_api import SyncSamplingAPI
from sample_factory.algo.utils.context import reset_global_context
from sample_factory.algo.utils.env_info import extract_env_info
from sample_factory.algo.utils.make_env import make_env_func_batched
from sample_factory.algo.utils.model_sharing import ParameterServer
from sample_factory.algo.utils.rl_utils import samples_per_trajectory
from sample_factory.algo.utils.tensor_dict import TensorDict, cat_tensordicts
from sample_factory.cfg.arguments import verify_cfg
from sample_factory.utils.attr_dict import AttrDict
from sf_examples.train_pettingzoo_env import parse_custom_args, register_custom_components


class _RecordKLsScheduler(LearningRateScheduler):
    def __init__(self):
        self.recorded_kls: List[float] = []

    def invoke_after_each_minibatch(self):
        return True

    def update(self, current_lr, recent_kls, env_steps):
        self.recorded_kls = list(recent_kls)
        return current_lr


def _collect_masked_batch(kl_loss_coeff: float) -> Tuple[Learner, TensorDict, int, int]:
    """Collect one batch of experience in an env with action masks (PettingZoo tictactoe)."""
    cfg = parse_custom_args(argv=["--algo=APPO", "--env=tictactoe_v3", "--experiment=test_learner_action_mask"])
    cfg.num_workers = 2
    cfg.rollout = 8
    cfg.batch_size = 32
    cfg.num_batches_per_epoch = 1
    cfg.num_epochs = 1
    cfg.device = "cpu"
    cfg.serial_mode = True
    cfg.decorrelate_envs_on_one_worker = False
    cfg.normalize_returns = False
    cfg.normalize_input = False
    cfg.use_rnn = False
    cfg.recurrence = 1
    cfg.kl_loss_coeff = kl_loss_coeff

    tmp_env = make_env_func_batched(cfg, env_config=None)
    env_info = extract_env_info(tmp_env, cfg)
    assert verify_cfg(cfg, env_info)
    assert "action_mask" in env_info.obs_space.spaces

    policy_id = 0
    policy_versions = torch.zeros([cfg.num_policies], dtype=torch.int32)
    param_server = ParameterServer(policy_id, policy_versions, cfg.serial_mode)
    sampler = SyncSamplingAPI(cfg, env_info, param_servers={policy_id: param_server})

    learner: Learner = Learner(cfg, env_info, policy_versions, policy_id, param_server)
    init_model_data = learner.init()
    sampler.start({policy_id: init_model_data})

    trajectories = []
    sampled = 0
    while sampled < cfg.batch_size:
        traj = sampler.get_trajectories_sync()
        assert traj is not None
        sampled += samples_per_trajectory(traj)
        trajectories.append(traj)

    sampler.stop()

    # noinspection PyProtectedMember
    dataset, experience_size, num_invalids = learner._prepare_batch(cat_tensordicts(copy.deepcopy(trajectories)))

    valids = dataset["valids"]
    assert valids.any()
    # make sure the test data actually exercises masking
    assert (dataset["normalized_obs"]["action_mask"][valids] == 0).any()

    return learner, dataset, experience_size, num_invalids


class TestLearnerActionMask:
    """
    Experience is collected with the masked policy, so at unchanged parameters the learner must reproduce
    the behavior policy exactly: the PPO ratio must be 1 and the KL-divergence must be 0.
    """

    @pytest.fixture(scope="class", autouse=True)
    def register_pettingzoo_fixture(self):
        register_custom_components()
        yield
        reset_global_context()

    def test_ratio_and_kl_loss(self):
        learner, dataset, _, num_invalids = _collect_masked_batch(kl_loss_coeff=0.1)
        mb = AttrDict(dataset)
        valids = mb.valids
        action_mask = mb.normalized_obs["action_mask"]

        with torch.no_grad():
            # noinspection PyProtectedMember
            action_distribution, _, _, kl_old, _, _, loss_summaries = learner._calculate_losses(mb, num_invalids)

        ratio = loss_summaries["ratio"][valids]
        assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4), ratio
        assert torch.allclose(kl_old, torch.zeros_like(kl_old), atol=1e-4), kl_old

        # the learner's action distribution must not assign probability to masked actions
        masked_probs = action_distribution.probs[valids] * (action_mask[valids] == 0)
        assert torch.all(masked_probs < 1e-6)

    def test_kl_metric(self):
        # with kl_loss_coeff == 0 the KL-divergence that is reported and passed to the LR scheduler
        # is computed separately in _train()
        learner, dataset, experience_size, num_invalids = _collect_masked_batch(kl_loss_coeff=0.0)
        scheduler = _RecordKLsScheduler()
        learner.lr_scheduler = scheduler

        # noinspection PyProtectedMember
        learner._train(dataset, learner.cfg.batch_size, experience_size, num_invalids)

        # a single minibatch, so this KL-divergence is computed before the first parameter update
        assert len(scheduler.recorded_kls) == 1
        assert abs(scheduler.recorded_kls[0]) < 1e-4, scheduler.recorded_kls
