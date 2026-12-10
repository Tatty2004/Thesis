"""Model C: tabular CFR against the exact 3-seat and HU oracles; bucketers; BucketPolicy and ThresholdPolicy."""
import numpy as np
import torch

from cucurucho.exact.hu import HUGame
from cucurucho.exact.three import ThreeGame
from cucurucho.features import FEATURE_NAMES, equity_features
from cucurucho.policy import load_policy, profile_tensor
from cucurucho.tabular import (BucketPolicy, HandIndexBucketer, JointEquityBucketer, TabularCFR,
                               ThresholdPolicy, bucketer_from_dict)


def _three_dataset(sizes, seed):
    rng = np.random.default_rng(seed)
    N0, N1, N2 = sizes
    W01, W02, W12 = rng.random((N0, N1)), rng.random((N0, N2)), rng.random((N1, N2))
    W3 = rng.random((N0, N1, N2, 3))
    W3 /= W3.sum(-1, keepdims=True)
    g = ThreeGame(W01, W02, W12, W3)
    W = np.zeros((N0, N1, N2, 8, 3))
    W[..., 1, 0] = W[..., 2, 1] = W[..., 4, 2] = 1
    W[..., 3, 0], W[..., 3, 1] = W01[:, :, None], 1 - W01[:, :, None]
    W[..., 5, 0], W[..., 5, 2] = W02[:, None, :], 1 - W02[:, None, :]
    W[..., 6, 1], W[..., 6, 2] = W12[None], 1 - W12[None]
    W[..., 7, :] = W3
    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(N0), np.arange(N1), np.arange(N2), indexing="ij"))
    return g, torch.as_tensor(W.reshape(-1, 8, 3), dtype=torch.float64), torch.as_tensor(np.stack([i, j, k], 1))


def _to_three_profile(sigma, sizes):
    return [sigma[s, :, : sizes[s]].T.double().numpy() for s in range(3)]


def test_tabular_cfr_nash_conv_matches_three_game():
    sizes = (5, 4, 6)
    g, W, b = _three_dataset(sizes, 0)
    cfr = TabularCFR(3, max(sizes))
    rng = torch.Generator().manual_seed(0)
    sigma = torch.rand(3, 4, max(sizes), generator=rng)
    sigma[2, 0] = 1
    ours = cfr.nash_conv(W, b, sigma=sigma)
    ref = g.evaluate(_to_three_profile(sigma, sizes))
    assert np.allclose(ours["values"], ref["values"], atol=1e-5)
    assert np.allclose(ours["gains"], ref["gains"], atol=1e-5)
    for _ in range(400):
        cfr.iterate(W, b)
    nc = cfr.nash_conv(W, b)["nash_conv"]
    assert nc < 0.05 * ours["nash_conv"] and nc < 1e-2
    assert abs(g.nash_conv(_to_three_profile(cfr.average(), sizes)) - nc) < 1e-4


def test_tabular_cfr_hu_reaches_lp_value():
    rng = np.random.default_rng(1)
    n0, n1 = 12, 10
    I, J = (a.ravel() for a in np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij"))
    W0 = rng.random(len(I))
    lp = HUGame(I, J, W0, n0, n1).solve_lp()
    W = torch.zeros(len(I), 4, 2, dtype=torch.float64)
    W[:, 1, 0] = 1
    W[:, 2, 1] = 1
    W[:, 3, 0], W[:, 3, 1] = torch.as_tensor(W0), torch.as_tensor(1 - W0)
    b = torch.as_tensor(np.stack([I, J], 1))
    for scheme in ("dcfr", "cfr+", "linear"):
        cfr = TabularCFR(2, max(n0, n1), scheme=scheme)
        for _ in range(1500):
            cfr.iterate(W, b)
        ev = cfr.nash_conv(W, b)
        assert ev["exploitability"] < 2e-3, scheme
        assert abs(ev["values"][0] - lp["value0"]) < 5e-3, scheme


def test_equity_features_deterministic_and_sane():
    rng = np.random.default_rng(2)
    c = torch.as_tensor(np.argsort(rng.random((300, 52)), 1)[:, :11])
    holes, flops = c[:, :5], c[:, 5:].reshape(-1, 2, 3)
    F = equity_features(holes, flops, 4, samples=128)
    assert F.shape == (300, 12) and len(FEATURE_NAMES(4)) == 12
    assert torch.equal(F, equity_features(holes, flops, 4, samples=128))
    assert torch.equal(F[7:9], equity_features(holes[7:9], flops[7:9], 4, samples=128))
    for j in (1, 2, 3):
        col = 4 * (j - 1)
        assert torch.allclose(F[:, col + 2], (F[:, col] + F[:, col + 1]) / 2)
        assert abs(float(F[:, col + 2].mean()) - 1 / (j + 1)) < 0.02
        assert bool((F[:, col + 3] <= torch.minimum(F[:, col], F[:, col + 1]) + 1e-6).all())
    # equity drops as opponents are added
    assert float(F[:, 2].mean()) > float(F[:, 6].mean()) > float(F[:, 10].mean())


def test_bucketers_and_policies_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    c = torch.as_tensor(np.argsort(rng.random((400, 52)), 1)[:, :11])
    holes, flops = c[:, :5], c[:, 5:].reshape(-1, 2, 3)
    n = 3
    F = equity_features(holes, flops, n, samples=64)
    bk = JointEquityBucketer.fit(F, n, nb=4, ns=2, samples=64)
    assert bk.num_buckets == 32
    ids = bk.bucket_from_features(F)
    assert int(ids.min()) >= 0 and int(ids.max()) < 32 and len(torch.unique(ids)) > 16
    assert torch.equal(bk(holes, flops), ids)
    bk2 = bucketer_from_dict(bk.to_dict())
    assert torch.equal(bk2(holes[:20], flops[:20]), ids[:20])
    hi = HandIndexBucketer(range(52))
    assert len(torch.unique(hi(holes))) == len({tuple(sorted(h)) for h in holes.tolist()})
    # BucketPolicy: prob_bet, profile and profile_tensor agree, and save/load via core's load_policy
    T = torch.rand(n, 4, 32, generator=torch.Generator().manual_seed(0))
    pol = BucketPolicy({n: T}, {n: bk})
    deal_holes = torch.stack([torch.as_tensor(np.argsort(rng.random(52))[:15]).reshape(3, 5) for _ in range(20)])
    deal_flops = torch.stack([torch.as_tensor(np.setdiff1d(np.arange(52), dh.reshape(-1).numpy())[:6]).reshape(2, 3)
                              for dh in deal_holes])
    P1 = profile_tensor(pol, deal_holes, deal_flops, n)
    P2 = profile_tensor([pol] * n, deal_holes, deal_flops, n)
    assert torch.allclose(P1, P2)
    pol.save(tmp_path / "c")
    P3 = profile_tensor(load_policy(tmp_path / "c"), deal_holes, deal_flops, n)
    assert torch.allclose(P1, P3)
    # ThresholdPolicy: profile matches prob_bet and the no-contest slot bets
    th = ThresholdPolicy(samples=64)
    Q1 = profile_tensor(th, deal_holes, deal_flops, n)
    Q2 = profile_tensor([th] * n, deal_holes, deal_flops, n)
    assert torch.allclose(Q1, Q2) and bool((Q1[:, n - 1, 0] == 1).all())
    th.save(tmp_path / "t")
    assert torch.allclose(profile_tensor(load_policy(tmp_path / "t"), deal_holes, deal_flops, n), Q1)
