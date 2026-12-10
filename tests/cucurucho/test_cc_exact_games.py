"""The gate games: SmallDeckHU and Pools3 against core's exact deal tables, their solvers, TablePolicy."""
import numpy as np
import pytest
import torch

from cucurucho.exact import Pools3, SmallDeckHU, TablePolicy
from cucurucho.exact.gate import main as gate_main
from cucurucho.policy import load_policy
from cucurucho.rules import deal_tables


@pytest.fixture(scope="module")
def small():
    return SmallDeckHU()


def test_small_hu_sizes_and_W_vs_core(small):
    assert len(small.deck) == 21 and len(small.hands) == 3003
    assert small.num_deals == 3003 * 252
    assert np.allclose(np.bincount(small.I, minlength=3003), 252)
    d = small.sample(25, torch.Generator().manual_seed(0))
    W = deal_tables(d.holes, d.flops, deck=small.deck)   # all 30 runouts, enumerated by core
    assert torch.allclose(W, d.W, atol=1e-6)


def test_small_hu_solve_and_exploitability(small, tmp_path):
    pol, v = small.solve()
    assert small.exploitability(pol) < 1e-7
    _, _, r = small._solution
    assert abs(r["value0_lp0"] - r["value0_lp1"]) < 1e-8
    base = small.baselines()
    # measured 2026-12-10: always-bet 0.0396, 50/50 0.510, 1/3-equity threshold 0.00045 (nearly optimal here)
    assert base["always_bet"] > 0.01 and base["random_50_50"] > 0.1 and 1e-6 < base["equity_1_3"] < 0.01
    pol.save(tmp_path / "p")
    pol2 = load_policy(tmp_path / "p")
    assert small.exploitability(pol2) < 1e-7
    out = gate_main(["--game", "small_hu", "--policy", str(tmp_path / "p")])
    assert out["exploitability"] < 1e-7


def test_table_policy_lookup():
    hands = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14]])
    probs = torch.rand(3, 4, 3, generator=torch.Generator().manual_seed(0))
    t = TablePolicy(3, hands, probs)
    q = torch.tensor([[9, 8, 7, 6, 5], [0, 4, 3, 2, 1]])
    f = torch.zeros(2, 2, 3, dtype=torch.long)
    assert torch.allclose(t.prob_bet(q, f, 3, 1, 1), probs[1, 1, [1, 0]])
    assert bool((t.prob_bet(q, f, 3, 2, 0) == 1).all())
    with pytest.raises(KeyError):
        t.prob_bet(torch.tensor([[0, 1, 2, 3, 5]]), f[:1], 3, 0, 0)


def test_pools3_W_vs_core_and_solver():
    g = Pools3(hands_per_pool=12, seed=1)
    cards = [set(map(int, p)) for p in g.pools] + [set(map(int, g.runout_pool)), set(map(int, g.flops.ravel()))]
    assert sum(len(c) for c in cards) == 52 and len(set().union(*cards)) == 52
    d = g.sample(6, torch.Generator().manual_seed(2))
    # core's W with every runout drawn from the runout pool (deck = pool + flops + the hands)
    for b in range(6):
        deck = sorted(set(map(int, g.runout_pool)) | set(map(int, g.flops.ravel())) | set(map(int, d.holes[b].reshape(-1))))
        W = deal_tables(d.holes[b:b + 1], d.flops[b:b + 1], deck=deck)
        assert torch.allclose(W[0], d.W[b], atol=1e-6)
    pol, nc = g.solve(iters=1500)
    base = g.baselines()
    assert nc < 0.05 * base["random_50_50"]
    nc2, gains = g.nash_conv(pol)
    assert abs(nc2 - nc) < 1e-5 and len(gains) == 3
