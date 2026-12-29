from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module

from sample_factory.algo.utils.env_info import EnvInfo
from sample_factory.algo.utils.tensor_dict import TensorDict
from sample_factory.algo.utils.tensor_utils import ensure_torch_tensor
from sample_factory.utils.typing import Config


def _get_batch_size(cfg: Config) -> int:
    if str(cfg.algo).upper() == "DQN":
        dqn_batch_size = getattr(cfg, "dqn_batch_size", 0)
        if dqn_batch_size > 0:
            return dqn_batch_size
    return cfg.batch_size


def trajectories_per_minibatch(cfg: Config) -> int:
    return _get_batch_size(cfg) // cfg.rollout


def trajectories_per_training_iteration(cfg: Config) -> int:
    return cfg.num_batches_per_epoch * trajectories_per_minibatch(cfg)


def total_num_envs(cfg: Config) -> int:
    return cfg.num_workers * cfg.num_envs_per_worker


def total_num_agents(cfg: Config, env_info: EnvInfo) -> int:
    return total_num_envs(cfg) * env_info.num_agents


def num_agents_per_worker(cfg: Config, env_info: EnvInfo) -> int:
    return cfg.num_envs_per_worker * env_info.num_agents


def prepare_and_normalize_obs(model: Module, obs: TensorDict | Dict[str, Tensor]) -> TensorDict | Dict[str, Tensor]:
    for key, x in obs.items():
        obs[key] = ensure_torch_tensor(x).to(model.device_for_input_tensor(key))
    normalized_obs = model.normalize_obs(obs)
    for key, x in normalized_obs.items():
        normalized_obs[key] = x.type(model.type_for_input_tensor(key))
    return normalized_obs


def samples_per_trajectory(trajectory: TensorDict) -> int:
    shape = trajectory["rewards"].shape
    batch, rollout = shape[0], shape[1]
    return batch * rollout


def calculate_discounted_sum_torch(
    x: Tensor, dones: Tensor, valids: Tensor, discount: float, x_last: Optional[Tensor] = None
) -> Tensor:
    """
    Computing cumulative sum (of something) for the trajectory, taking episode termination into consideration.
    """
    # Coefficient of the next step's cumulative sum, computed for all steps at once so that the sequential loop
    # below is a single fused op per step. Do not discount invalid steps so we can entirely skip a part of the
    # trajectory (x should be already multiplied by valids), and do not bootstrap across episode boundaries.
    coeffs = ((discount * valids + (1 - valids)) * (1.0 - dones)).contiguous()
    x = x.contiguous()

    discounted_sum = torch.empty_like(x)
    cumulative = torch.zeros_like(x[-1]) if x_last is None else x_last
    for i in range(len(x) - 1, -1, -1):
        cumulative = torch.addcmul(x[i], coeffs[i], cumulative)
        discounted_sum[i] = cumulative

    return discounted_sum


# noinspection NonAsciiCharacters
def gae_advantages(rewards: Tensor, dones: Tensor, values: Tensor, valids: Tensor, γ: float, λ: float) -> Tensor:
    rewards = rewards.transpose(0, 1)  # [E, T] -> [T, E]
    dones = dones.transpose(0, 1).float()  # [E, T] -> [T, E]
    values = values.transpose(0, 1)  # [E, T+1] -> [T+1, E]
    valids = valids.transpose(0, 1).float()  # [E, T+1] -> [T+1, E]

    assert len(rewards) == len(dones)
    assert len(rewards) + 1 == len(values)

    # section 3 in GAE paper: calculating advantages
    deltas = (rewards - values[:-1]) * valids[:-1] + (1 - dones) * (γ * values[1:] * valids[1:])

    advantages = calculate_discounted_sum_torch(deltas, dones, valids[:-1], γ * λ)

    # transpose advantages back to [E, T] before creating a single experience buffer
    advantages.transpose_(0, 1)
    return advantages


DonesType = Union[bool, np.ndarray, Tensor, Sequence[bool]]


def make_dones(terminated: DonesType, truncated: DonesType) -> DonesType:
    """
    Make dones from terminated/truncated (gym 0.26.0 changes).
    Assumes that terminated and truncated are the same type and shape.
    """
    if isinstance(terminated, (bool, np.ndarray, Tensor)):
        return terminated | truncated
    elif isinstance(terminated, Sequence):
        return [t | truncated[i] for i, t in enumerate(terminated)]

    raise ValueError(f"Unknown {type(terminated)=}")
