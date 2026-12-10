"""Deal tables and payoffs against a plain-Python brute force built on the reference ranker."""
import numpy as np
import pytest
import torch

from cucurucho.cards import small_deck
from cucurucho.reference import ref_plo
from cucurucho.rules import all_runouts, deal_tables, payoffs, remaining_cards, sample_runouts


def _random_deals(B, n, seed, deck=None):
    rng = np.random.default_rng(seed)
    deck = np.arange(52) if deck is None else np.asarray(deck)
    holes = np.empty((B, n, 5), dtype=np.int64)
    flops = np.empty((B, 2, 3), dtype=np.int64)
    for b in range(B):
        c = rng.permutation(deck)[: 5 * n + 6]
        holes[b] = c[: 5 * n].reshape(n, 5)
        flops[b] = c[5 * n:].reshape(2, 3)
    return holes, flops


def _brute_W(holes, flops, runouts):
    """Plain Python W[S, i] for one deal from explicit runouts (turnA, riverA, turnB, riverB)."""
    n = holes.shape[0]
    W = np.zeros((2 ** n, n))
    for ro in runouts:
        boards = [list(flops[0]) + list(ro[0:2]), list(flops[1]) + list(ro[2:4])]
        vals = [[ref_plo(holes[i], bd) for i in range(n)] for bd in boards]
        for S in range(1, 2 ** n):
            seats = [i for i in range(n) if S >> i & 1]
            for v in vals:
                best = max(v[i] for i in seats)
                win = [i for i in seats if v[i] == best]
                for i in win:
                    W[S, i] += 0.5 / len(win)
    return W / len(runouts)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_deal_tables_vs_brute_force(n):
    holes, flops = _random_deals(3, n, seed=n)
    gen = torch.Generator().manual_seed(n)
    ro = sample_runouts(torch.as_tensor(holes), torch.as_tensor(flops), 12, gen)
    W = deal_tables(holes, flops, runouts=ro.numpy())
    for b in range(3):
        ref = _brute_W(holes[b], flops[b], ro[b].numpy())
        assert np.allclose(W[b], ref, atol=1e-6)


def test_rows_sum_to_one_and_singletons():
    n = 4
    holes, flops = _random_deals(5, n, seed=7)
    W = deal_tables(holes, flops, R=20, gen=torch.Generator().manual_seed(0))
    assert np.allclose(W[:, 0], 0)
    assert np.allclose(W[:, 1:].sum(-1), 1, atol=1e-5)
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        assert np.allclose(W[:, 1 << i], e)
    # a seat outside S never wins anything
    for S in range(2 ** n):
        for i in range(n):
            if not S >> i & 1:
                assert np.all(W[:, S, i] == 0)


def test_payoffs_zero_sum_and_values():
    n = 3
    holes, flops = _random_deals(4, n, seed=3)
    W = deal_tables(holes, flops, R=10, gen=torch.Generator().manual_seed(1))
    U = payoffs(W, n)
    assert np.allclose(U[:, 1:].sum(-1), 0, atol=1e-5)
    # only seat 0 bet: it wins the 3 antes, net +2; the others lose their ante
    assert np.allclose(U[:, 1], [2, -1, -1])
    # everyone bet: pot 3 + 9 = 12, seat i gets 12 W - 1 - 3
    assert np.allclose(U[:, 7], 12 * W[:, 7] - 4, atol=1e-5)


def test_exact_enumeration_small_deck():
    deck = small_deck("89TJQKA", "cdh")  # 21 cards
    holes, flops = _random_deals(2, 2, seed=11, deck=deck)
    ro = all_runouts(torch.as_tensor(holes), torch.as_tensor(flops), deck)
    m = 21 - 16
    assert ro.shape == (2, m * (m - 1) // 2 * (m - 2) * (m - 3) // 2, 4)
    assert bool((torch.sort(ro, -1).values.diff(dim=-1) != 0).all())
    W = deal_tables(holes, flops, deck=deck)
    for b in range(2):
        assert np.allclose(W[b], _brute_W(holes[b], flops[b], ro[b].numpy()), atol=1e-6)


def test_bad_deals_raise():
    holes, flops = _random_deals(1, 2, seed=0)
    holes[0, 1, 0] = holes[0, 0, 0]
    with pytest.raises(ValueError):
        remaining_cards(torch.as_tensor(holes), torch.as_tensor(flops))
    holes, flops = _random_deals(1, 2, seed=0)
    with pytest.raises(ValueError):
        remaining_cards(torch.as_tensor(holes), torch.as_tensor(flops), deck=small_deck("89TJQKA", "cdh"))


def test_sampled_runouts_avoid_dead_cards():
    holes, flops = _random_deals(8, 6, seed=5)
    ro = sample_runouts(torch.as_tensor(holes), torch.as_tensor(flops), 50, torch.Generator().manual_seed(2))
    for b in range(8):
        dead = set(holes[b].ravel()) | set(flops[b].ravel())
        for r in ro[b].numpy():
            assert len(set(r)) == 4 and not dead & set(r)
