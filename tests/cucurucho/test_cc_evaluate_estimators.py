"""Eval stream: estimator math and glue, on synthetic games (no core modules needed).

The toy game keeps the real betting structure (n seats, sequential bet/fold, the no-contest seat,
pot n + n|S|) but replaces cards with one integer per player (highest card among the bettors wins the
pot). Its best response is found independently by enumerating every pure strategy of the hero seat.
"""
from __future__ import annotations

import itertools

import pytest
import torch

from cucurucho.evaluate.br import br_gains, nash_conv
from cucurucho.evaluate.estimators import hero_estimates, mean_ci
from cucurucho.evaluate.reference_dp import random_W, ref_action_values


# ---------------------------------------------------------------- toy game + helpers
class ToyGame:
    def __init__(self, n: int, D: int):
        self.n, self.D, self.R, self.device = n, D, None, torch.device("cpu")

    def heroes(self, N, gen):
        cards = torch.arange(self.D)
        if N != "all":
            cards = torch.randint(self.D, (int(N),), generator=gen)
        return cards[:, None].expand(-1, 5).clone(), torch.zeros(cards.shape[0], 2, 3, dtype=torch.long)

    def others(self, hero, flops, seat, M, gen):
        rows = []
        for c in hero[:, 0].tolist():
            left = [x for x in range(self.D) if x != c]
            perms = list(itertools.permutations(left, self.n - 1))
            rows.append([list(p[:seat]) + [c] + list(p[seat:]) for p in perms])
        allh = torch.tensor(rows, dtype=torch.long)  # [N, K, n]
        if M == "all":
            K = allh.shape[1]
            w = torch.full((allh.shape[0], K), 1.0 / K, dtype=torch.float64)
            return allh[..., None].expand(*allh.shape, 5).clone(), w
        idx = torch.randint(allh.shape[1], (allh.shape[0], int(M)), generator=gen)
        pick = allh.gather(1, idx[..., None].expand(-1, -1, self.n))
        return pick[..., None].expand(*pick.shape, 5).clone(), None

    def tables(self, holes, flops, gen):
        card = holes[..., 0].double()  # [X, n]
        n = self.n
        W = torch.zeros(card.shape[0], 2 ** n, n, dtype=torch.float64)
        for S in range(1, 2 ** n):
            mem = torch.tensor([(S >> j) & 1 for j in range(n)], dtype=torch.bool)
            masked = torch.where(mem[None], card, torch.full_like(card, -1.0))
            W[torch.arange(card.shape[0]), S, masked.argmax(1)] = 1.0
        return W

    def describe(self):
        return {"game": "toy", "n": self.n, "D": self.D}


class TablePolicy:
    def __init__(self, tables, name="table"):
        self.tables, self.name = tables, name  # tables[seat]: [D, 2^seat]

    def prob_bet(self, holes, flops, n, seat, h):
        return self.tables[seat][holes[:, 0], h]


def simple_profile(policy, holes, flops, n):
    pols = policy if isinstance(policy, (list, tuple)) else [policy] * n
    B = holes.shape[0]
    P = torch.zeros(B, n, 2 ** (n - 1), dtype=torch.float64)
    for k in range(n):
        for h in range(2 ** k):
            P[:, k, h] = pols[k].prob_bet(holes[:, k], flops, n, k, h).double()
    P[:, n - 1, 0] = 1.0
    return P


def random_tables(n, D, gen):
    return [torch.rand(D, 2 ** k, generator=gen, dtype=torch.float64) for k in range(n)]


def brute_force_br(n, D, tables, seat):
    """max over every pure strategy of `seat` of its expected payoff, uniform deals; and the policy value."""
    deals = torch.tensor(list(itertools.permutations(range(D), n)), dtype=torch.long)  # [Dl, n]
    holes = deals[..., None].expand(-1, -1, 5)
    game = ToyGame(n, D)
    W = game.tables(holes, None, None)
    base = TablePolicy(tables)
    P = simple_profile(base, holes, None, n)
    _, _, V = ref_action_values(W, P)
    pol_value = float(V[:, seat].mean())
    infosets = [(c, h) for c in range(D) for h in range(2 ** seat) if not (seat == n - 1 and h == 0)]
    best = -1e9
    for bits in itertools.product([0.0, 1.0], repeat=len(infosets)):
        Ps = P.clone()
        for (c, h), b in zip(infosets, bits):
            Ps[deals[:, seat] == c, seat, h] = b
        _, _, Vs = ref_action_values(W, Ps)
        best = max(best, float(Vs[:, seat].mean()))
    return best, pol_value


# ---------------------------------------------------------------- tests
def test_reference_dp_zero_sum_and_consistency():
    g = torch.Generator().manual_seed(0)
    for n in range(2, 7):
        B = 16
        W = random_W(B, n, g)
        P = torch.rand(B, n, 2 ** (n - 1), generator=g, dtype=torch.float64)
        P[:, n - 1, 0] = 1.0
        Q, reach, V = ref_action_values(W, P)
        assert torch.allclose(V.sum(1), torch.zeros(B, dtype=torch.float64), atol=1e-12)
        for k in range(n):
            Hk = 2 ** k
            assert torch.allclose(reach[:, k, :Hk].sum(1), torch.ones(B, dtype=torch.float64), atol=1e-12)
            p = P[:, k, :Hk]
            v = (reach[:, k, :Hk] * (p * Q[:, k, :Hk, 1] + (1 - p) * Q[:, k, :Hk, 0])).sum(1)
            assert torch.allclose(v, V[:, k], atol=1e-12)
            fold = Q[:, k, :Hk, 0] if k < n - 1 else Q[:, k, 1:Hk, 0]
            assert torch.allclose(fold, -torch.ones_like(fold))  # folding loses the ante, always


def test_estimators_noise_free_and_forced():
    g = torch.Generator().manual_seed(1)
    B, M, H = 7, 6, 4
    base_q = torch.randn(B, 1, H, 2, generator=g, dtype=torch.float64)
    base_r = torch.rand(B, 1, H, generator=g, dtype=torch.float64)
    Q, reach = base_q.expand(B, M, H, 2), base_r.expand(B, M, H)
    p = torch.rand(B, H, generator=g, dtype=torch.float64)
    est = hero_estimates(Q, reach, p)
    J = base_r[:, 0, :, None] * base_q[:, 0]
    assert torch.allclose(est["br"], J.max(-1).values.sum(-1))
    assert torch.allclose(est["br_split"], est["br"])
    assert (est["gain"] >= -1e-12).all()
    forced = torch.tensor([True, False, False, False])
    est2 = hero_estimates(Q, reach, p, forced)
    j0 = J[:, 0, 1]
    assert torch.allclose(est2["br"] - est2["pol"],
                          (J[:, 1:].max(-1).values - (p[:, 1:] * J[:, 1:, 1] + (1 - p[:, 1:]) * J[:, 1:, 0])).sum(-1))
    assert torch.allclose(est2["br"], j0 + J[:, 1:].max(-1).values.sum(-1))


def test_estimators_bias_brackets_truth():
    """Noisy samples: E[plug-in BR] >= true BR >= E[split BR] (the two estimates bracket the truth)."""
    g = torch.Generator().manual_seed(2)
    B, M, H = 4000, 16, 2
    mu = torch.tensor([[0.0, 0.05], [0.2, -0.1]], dtype=torch.float64)  # [H, 2] true joint values
    Q = mu[None, None] + 0.8 * torch.randn(B, M, H, 2, generator=g, dtype=torch.float64)
    reach = torch.ones(B, M, H, dtype=torch.float64)
    est = hero_estimates(Q, reach, torch.full((B, H), 0.5, dtype=torch.float64))
    truth = float(mu.max(-1).values.sum())
    up, lo = mean_ci(est["br"]), mean_ci(est["br_split"])
    assert up["mean"] - up["ci"] > truth          # biased up, clearly
    assert lo["mean"] + lo["ci"] < truth + 0.02   # biased down (or unbiased)
    assert lo["mean"] < up["mean"]


@pytest.mark.parametrize("n,D", [(2, 5), (3, 4)])
def test_br_exact_mode_matches_pure_strategy_brute_force(n, D):
    g = torch.Generator().manual_seed(10 * n + D)
    tables = random_tables(n, D, g)
    pol = TablePolicy(tables)
    game = ToyGame(n, D)
    for seat in range(n):  # (n=3, seat 2: 12 infosets -> 4096 pure strategies)
        r = br_gains(pol, n, seat, hero_samples="all", M="all", game=game, profile_fn=simple_profile,
                     values_fn=ref_action_values)
        best, pv = brute_force_br(n, D, tables, seat)
        assert abs(r["value"] - pv) < 1e-10, (seat, r["value"], pv)
        assert abs(r["br_value"] - best) < 1e-10, (seat, r["br_value"], best)
        assert r["reach_mass_err"] < 1e-12 and r["pol_vs_V"] < 1e-10
    nc = nash_conv(pol, n, hero_samples="all", M="all", game=game, profile_fn=simple_profile,
                   values_fn=ref_action_values)
    assert abs(nc["value_sum"]) < 1e-10  # zero-sum across seats


def test_br_sampled_mode_is_consistent_with_exact():
    n, D = 3, 6
    g = torch.Generator().manual_seed(5)
    pol = TablePolicy(random_tables(n, D, g))
    game = ToyGame(n, D)
    for seat in range(n):
        ex = br_gains(pol, n, seat, hero_samples="all", M="all", game=game, profile_fn=simple_profile,
                      values_fn=ref_action_values)
        mc = br_gains(pol, n, seat, hero_samples=3000, M=64, game=game, profile_fn=simple_profile,
                      values_fn=ref_action_values, seed=3)
        # the policy value is unbiased; the plug-in gain sits above the exact gain and the split below
        assert abs(mc["value"] - ex["value"]) < 3 * mc["value_ci"] + 1e-9
        assert mc["gain"] + 3 * mc["gain_ci"] >= ex["gain"]
        assert mc["gain_split"] - 3 * mc["gain_split_ci"] <= ex["gain"]
