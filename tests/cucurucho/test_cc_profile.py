"""profile.action_values against a direct walk of the game tree."""
import numpy as np
import pytest
import torch

from cucurucho.profile import action_values
from cucurucho.rules import payoffs


def _random_W(B, n, rng):
    W = np.zeros((B, 2 ** n, n))
    for S in range(1, 2 ** n):
        seats = [i for i in range(n) if S >> i & 1]
        x = rng.random((B, len(seats)))
        W[:, S, seats] = x / x.sum(1, keepdims=True)
    return W


def _walk(U, P, n, k, h, S):
    """Expected payoff vector from seat k on, history h (bits of earlier seats), bettors so far S."""
    if k == n:
        return U[S]
    if k == n - 1 and h == 0:  # everyone folded: last seat wins without acting
        return U[1 << k]
    p = P[k, h]
    bet = _walk(U, P, n, k + 1, h | 1 << k, S | 1 << k)
    fold = _walk(U, P, n, k + 1, h, S)
    return p * bet + (1 - p) * fold


def _brute(W, P, n):
    U = payoffs(W, n)
    H = 2 ** (n - 1)
    Q = np.zeros((n, H, 2))
    reach = np.zeros((n, H))
    for k in range(n):
        for h in range(2 ** k):
            if k == n - 1 and h == 0:
                v = U[1 << k][k]
                Q[k, h] = v
            else:
                Q[k, h, 1] = _walk(U, P, n, k + 1, h | 1 << k, h | 1 << k)[k]
                Q[k, h, 0] = _walk(U, P, n, k + 1, h, h)[k]
            r = 1.0
            for j in range(k):
                r *= P[j, h & ((1 << j) - 1)] if h >> j & 1 else 1 - P[j, h & ((1 << j) - 1)]
            reach[k, h] = r
    V = _walk(U, P, n, 0, 0, 0)
    return Q, reach, V


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_action_values_vs_tree_walk(n):
    rng = np.random.default_rng(n)
    B = 3
    W = _random_W(B, n, rng)
    P = rng.random((B, n, 2 ** (n - 1)))
    Q, reach, V = action_values(torch.as_tensor(W), torch.as_tensor(P))
    for b in range(B):
        q, r, v = _brute(W[b], P[b], n)
        assert np.allclose(Q[b].numpy(), q, atol=1e-10)
        assert np.allclose(reach[b].numpy(), r, atol=1e-12)
        assert np.allclose(V[b].numpy(), v, atol=1e-10)


def test_values_consistent_and_zero_sum():
    n = 5
    rng = np.random.default_rng(0)
    W = torch.as_tensor(_random_W(4, n, rng))
    P = torch.as_tensor(rng.random((4, n, 2 ** (n - 1))))
    Q, reach, V = action_values(W, P)
    assert torch.allclose(V.sum(-1), torch.zeros(4, dtype=V.dtype), atol=1e-10)
    for k in range(n):
        Hk = 2 ** k
        p = P[:, k, :Hk].clone()
        if k == n - 1:
            p[:, 0] = 1.0
        vk = (reach[:, k, :Hk] * (p * Q[:, k, :Hk, 1] + (1 - p) * Q[:, k, :Hk, 0])).sum(-1)
        assert torch.allclose(vk, V[:, k], atol=1e-10)
        assert torch.allclose(reach[:, k, :Hk].sum(-1), torch.ones(4, dtype=V.dtype))


def test_float32_cuda_shapes_match_cpu():
    n = 3
    rng = np.random.default_rng(1)
    W = torch.as_tensor(_random_W(2, n, rng), dtype=torch.float32)
    P = torch.as_tensor(rng.random((2, n, 4)), dtype=torch.float32)
    Q, reach, V = action_values(W, P)
    assert Q.shape == (2, n, 4, 2) and reach.shape == (2, n, 4) and V.shape == (2, n)
    assert Q.dtype == torch.float32
    # entries past 2^k are zero
    assert torch.all(Q[:, 0, 1:] == 0) and torch.all(reach[:, 1, 2:] == 0)
