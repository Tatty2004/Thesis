"""Exact-game oracles: brute force vs core's DP, the HU LP vs DCFR, the 3-seat closed forms vs brute force."""
import numpy as np
import pytest
import torch

from cucurucho.exact.enum import enumerate_values
from cucurucho.exact.hu import HUGame
from cucurucho.exact.three import ThreeGame
from cucurucho.profile import action_values


def _random_W(B, n, rng):
    W = np.zeros((B, 2 ** n, n))
    for S in range(1, 2 ** n):
        seats = [i for i in range(n) if S >> i & 1]
        x = rng.random((B, len(seats)))
        W[:, S, seats] = x / x.sum(1, keepdims=True)
    return W


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_enum_matches_core_profile(n):
    rng = np.random.default_rng(10 + n)
    W = _random_W(6, n, rng)
    P = rng.random((6, n, 2 ** (n - 1)))
    Qe, re, Ve = enumerate_values(W, P, n)
    Qc, rc, Vc = action_values(torch.as_tensor(W), torch.as_tensor(P))
    assert np.allclose(Qe, Qc.numpy(), atol=1e-12)
    assert np.allclose(re, rc.numpy(), atol=1e-12)
    assert np.allclose(Ve, Vc.numpy(), atol=1e-12)


def _hu_instance(n0, n1, seed):
    rng = np.random.default_rng(seed)
    I, J = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
    I, J = I.ravel(), J.ravel()
    W0 = rng.random(len(I))
    w = rng.random(len(I))
    return HUGame(I, J, W0, n0, n1, w=w), I, J, W0, w / w.sum()


def test_hu_value_matches_enumeration():
    g, I, J, W0, w = _hu_instance(7, 5, 0)
    rng = np.random.default_rng(1)
    x, y = rng.random(7), rng.random(5)
    W = np.zeros((len(I), 4, 2))
    W[:, 1] = [1, 0]
    W[:, 2] = [0, 1]
    W[:, 3, 0], W[:, 3, 1] = W0, 1 - W0
    P = np.zeros((len(I), 2, 2))
    P[:, 0, 0] = x[I]
    P[:, 1, 1] = y[J]
    _, _, V = enumerate_values(W, P, 2)
    assert np.isclose(g.value(x, y), (w * V[:, 0]).sum(), atol=1e-12)
    assert np.isclose(-g.value(x, y), (w * V[:, 1]).sum(), atol=1e-12)
    # action values recombine into the value
    J0, J1 = g.action_values(x, y)
    assert np.isclose((x * J0[:, 1] + (1 - x) * J0[:, 0]).sum(), g.value(x, y))


def test_hu_lp_is_an_equilibrium_and_dcfr_converges():
    g, *_ = _hu_instance(30, 25, 2)
    lp = g.solve_lp()
    assert abs(lp["value0_lp0"] - lp["value0_lp1"]) < 1e-9
    assert lp["exploitability"] < 1e-9
    assert np.isclose(lp["value0"], lp["value0_lp0"], atol=1e-9)
    d = g.dcfr(iters=4000, target=1e-7)
    assert d["exploitability"] < 1e-5
    assert abs(d["value0"] - lp["value0"]) < 1e-4
    # exploitability of a fixed simple profile is positive and matches gains from brute-force best responses
    x, y = np.full(30, 0.5), np.full(25, 0.5)
    ev = g.evaluate(x, y)
    J0, J1 = g.action_values(x, y)
    br0 = J0.max(1).sum()
    br1 = J1.max(1).sum() + (g.p0 * (1 - x)).sum()  # J1 covers the bet branch; seat 0's folds give seat 1 +1
    assert np.isclose(ev["br0"], br0) and np.isclose(ev["br1"], br1)
    assert ev["exploitability"] > 0.01


def _three_instance(sizes, seed):
    rng = np.random.default_rng(seed)
    N0, N1, N2 = sizes
    W01, W02, W12 = rng.random((N0, N1)), rng.random((N0, N2)), rng.random((N1, N2))
    W3 = rng.random((N0, N1, N2, 3))
    W3 /= W3.sum(-1, keepdims=True)
    return ThreeGame(W01, W02, W12, W3)


def _three_full_W(g):
    """Per-deal [N0 N1 N2, 8, 3] tables for the brute force."""
    N0, N1, N2 = g.sizes
    W = np.zeros((N0, N1, N2, 8, 3))
    W[..., 1, 0] = W[..., 2, 1] = W[..., 4, 2] = 1
    W[..., 3, 0] = g.W01[:, :, None]
    W[..., 3, 1] = 1 - g.W01[:, :, None]
    W[..., 5, 0] = g.W02[:, None, :]
    W[..., 5, 2] = 1 - g.W02[:, None, :]
    W[..., 6, 1] = g.W12[None, :, :]
    W[..., 6, 2] = 1 - g.W12[None, :, :]
    W[..., 7, :] = g.W3
    return W.reshape(-1, 8, 3)


def test_three_action_values_match_enumeration():
    g = _three_instance((4, 3, 5), 3)
    N0, N1, N2 = g.sizes
    rng = np.random.default_rng(4)
    prof = [rng.random((N, 4)) for N in g.sizes]
    Js, xs = g.action_values(prof)
    W = _three_full_W(g)
    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(N0), np.arange(N1), np.arange(N2), indexing="ij"))
    P = np.stack([xs[0][i], xs[1][j], xs[2][k]], 1)  # [D, 3, 4]
    Q, reach, V = enumerate_values(W, P, 3)
    D = len(i)
    for s, own in enumerate((i, j, k)):
        Nown = g.sizes[s]
        ref = np.zeros((Nown, 4, 2))
        np.add.at(ref, own, reach[:, s, :, None] * Q[:, s])
        ref /= D / Nown  # mean over the other seats' hands
        assert np.allclose(Js[s], ref, atol=1e-12), s
    ev = g.evaluate(prof)
    assert np.allclose(ev["values"], V.mean(0), atol=1e-12)
    assert abs(ev["value_sum"]) < 1e-12


def test_three_solvers_reduce_nash_conv():
    g = _three_instance((6, 6, 6), 5)
    base = g.nash_conv([np.full((6, 4), 0.5)] * 3)
    d = g.dcfr(iters=3000, check_every=500)
    f = g.fictitious_play(iters=3000, check_every=500)
    assert d["nash_conv"] < 0.02 * base and d["nash_conv"] < 1e-2
    assert f["nash_conv"] < 0.1 * base
    for prof in (d["profile"], f["profile"]):
        assert all(np.all((p >= 0) & (p <= 1)) for p in prof)
    # a best response never gains against itself
    br = g.best_response(d["profile"])
    ev = g.evaluate(d["profile"])
    for s in range(3):
        mixed = [p.copy() for p in d["profile"]]
        mixed[s] = br[s]
        assert np.isclose(g.evaluate(mixed)["values"][s], ev["br_values"][s], atol=1e-12)
