import pytest
import torch

from sample_factory.algo.utils.rl_utils import calculate_discounted_sum_torch, gae_advantages


def reference_discounted_sum(x, dones, valids, discount, x_last=None):
    """Straightforward per-step implementation (the original version of calculate_discounted_sum_torch)."""
    cumulative = torch.zeros_like(x[-1]) if x_last is None else x_last
    discounted_sum = torch.zeros_like(x)
    for i in reversed(range(len(x))):
        discount_valid = discount * valids[i] + (1 - valids[i])
        cumulative = x[i] + discount_valid * cumulative * (1.0 - dones[i])
        discounted_sum[i] = cumulative
    return discounted_sum


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("with_x_last", [False, True])
def test_discounted_sum_matches_reference(transposed, with_x_last):
    torch.manual_seed(0)
    T, E = 37, 11
    shape = (E, T) if transposed else (T, E)
    x, dones, valids = torch.randn(shape), (torch.rand(shape) < 0.1).float(), (torch.rand(shape) < 0.9).float()
    if transposed:  # gae_advantages passes non-contiguous [T, E] views of [E, T] tensors
        x, dones, valids = x.T, dones.T, valids.T
    x_last = torch.randn(E) if with_x_last else None

    expected = reference_discounted_sum(x, dones, valids, 0.97, x_last)
    actual = calculate_discounted_sum_torch(x, dones, valids, 0.97, x_last)
    torch.testing.assert_close(actual, expected)


def test_discounted_sum_simple_episode():
    # rewards 1, 1, 1 with a termination after the second step: returns are [1 + 0.5, 1, 1]
    x = torch.tensor([[1.0], [1.0], [1.0]])
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    valids = torch.ones(3, 1)
    torch.testing.assert_close(
        calculate_discounted_sum_torch(x, dones, valids, 0.5), torch.tensor([[1.5], [1.0], [1.0]])
    )


def test_gae_advantages_shape_and_lambda_one():
    # with lambda = 1 and no terminations, GAE advantages are discounted returns minus values
    torch.manual_seed(0)
    E, T, gamma = 4, 6, 0.9
    rewards, values = torch.randn(E, T), torch.randn(E, T + 1)
    dones, valids = torch.zeros(E, T), torch.ones(E, T + 1)

    advantages = gae_advantages(rewards, dones, values, valids, gamma, 1.0)
    assert advantages.shape == (E, T)

    returns = torch.zeros(E, T)
    next_return = values[:, -1]
    for t in reversed(range(T)):
        next_return = rewards[:, t] + gamma * next_return
        returns[:, t] = next_return
    torch.testing.assert_close(advantages, returns - values[:, :-1])
