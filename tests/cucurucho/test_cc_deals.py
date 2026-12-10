"""Core M3: torch evaluator, deals, held-out split, opponents, equity, encode, policy tensor."""
import json
from itertools import permutations

import numpy as np
import pytest
import torch

from cucurucho import evaluator as E
from cucurucho.cards import format_flops, parse_cards, parse_flops
from cucurucho.deals import (TEST_FLOP_PAIRS, FullDealSource, canonical_flop_pair, is_heldout,
                             sample_opponents)
from cucurucho.encode import CTX_DIM, encode
from cucurucho.equity import mc_equity
from cucurucho.evaluator_torch import plo_value_t
from cucurucho.policy import load_policy, profile_tensor, save_policy


def test_torch_evaluator_matches_cpu():
    rng = np.random.default_rng(0)
    c = np.argsort(rng.random((50_000, 52)), 1)[:, :10]
    ours = plo_value_t(torch.as_tensor(c[:, :5]), torch.as_tensor(c[:, 5:]), chunk=7000).numpy()
    assert np.array_equal(ours, E.plo_value(c[:, :5], c[:, 5:]))
    # broadcasting: one hole against many boards
    one = plo_value_t(torch.as_tensor(c[0, :5]), torch.as_tensor(c[:10, 5:]))
    assert np.array_equal(one.numpy(), E.plo_value(c[0, :5], c[:10, 5:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_torch_evaluator_cuda():
    rng = np.random.default_rng(1)
    c = np.argsort(rng.random((200_000, 52)), 1)[:, :10]
    v = plo_value_t(torch.as_tensor(c[:, :5]).cuda(), torch.as_tensor(c[:, 5:]).cuda()).cpu().numpy()
    assert np.array_equal(v, E.plo_value(c[:, :5], c[:, 5:]))


def _variants(f):
    """All suit relabellings, card orders and board swaps of one flop pair."""
    rng = np.random.default_rng(2)
    out = []
    for perm in permutations(range(4)):
        g = 4 * (f // 4) + np.array(perm)[f % 4]
        g = np.stack([rng.permutation(g[0]), rng.permutation(g[1])])
        out.append(g)
        out.append(g[::-1].copy())
    return out


def test_canonical_flop_pair_invariance_and_split():
    f = parse_flops("QhJh4c/9s8s2d")
    vs = _variants(f)
    assert len({canonical_flop_pair(v) for v in vs}) == 1
    assert len(set(is_heldout(np.stack(vs)).tolist())) == 1
    # different strategic flop pairs differ
    assert canonical_flop_pair(f) != canonical_flop_pair(parse_flops("QhJh4c/9s8s2s"))
    rng = np.random.default_rng(3)
    many = np.argsort(rng.random((40_000, 52)), 1)[:, :6].reshape(-1, 2, 3)
    frac = is_heldout(many).mean()
    assert 0.04 < frac < 0.06
    t = is_heldout(torch.as_tensor(many[:100]))
    assert t.dtype == torch.bool and np.array_equal(t.numpy(), is_heldout(many[:100]))
    assert is_heldout(np.stack([parse_flops(s) for s in TEST_FLOP_PAIRS])).all()
    assert len(TEST_FLOP_PAIRS) == 3 and all("/" in s for s in TEST_FLOP_PAIRS)


@pytest.mark.parametrize("split", ["train", "heldout", "any"])
def test_full_deal_source(split):
    n = 3
    src = FullDealSource(n, R=8, split=split, device="cpu")
    d = src.sample(40, torch.Generator().manual_seed(5))
    assert d.holes.shape == (40, n, 5) and d.flops.shape == (40, 2, 3) and d.W.shape == (40, 8, n)
    allc = torch.cat([d.holes.reshape(40, -1), d.flops.reshape(40, -1)], 1)
    assert all(len(set(r.tolist())) == 5 * n + 6 for r in allc)
    assert torch.allclose(d.W[:, 1:].sum(-1), torch.ones(40, 7), atol=1e-5)
    ho = is_heldout(d.flops)
    if split == "train":
        assert not ho.any()
    if split == "heldout":
        assert ho.all()
    d2 = src.sample(40, torch.Generator().manual_seed(5))
    assert torch.equal(d.holes, d2.holes) and torch.equal(d.W, d2.W)


def test_sample_opponents():
    hero = torch.as_tensor(np.stack([parse_cards("AhKh7c7d2s"), parse_cards("2c3c4c5c6c")]))
    flops = torch.as_tensor(np.stack([parse_flops("QhJh4c/9s8s2d"), parse_flops("AsKsQs/JdTd9d")]))
    H = sample_opponents(hero, flops, 4, 2, 30, torch.Generator().manual_seed(0))
    assert H.shape == (2, 30, 4, 5)
    assert torch.equal(H[:, :, 2], hero[:, None].expand(2, 30, 5))
    for b in range(2):
        for m in range(30):
            cs = H[b, m].reshape(-1).tolist() + flops[b].reshape(-1).tolist()
            assert len(set(cs)) == 26


def test_mc_equity_sanity():
    gen = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(4)
    c = np.argsort(rng.random((400, 52)), 1)[:, :11]
    eq = mc_equity(torch.as_tensor(c[:, :5]), torch.as_tensor(c[:, 5:].reshape(-1, 2, 3)), 2, 64, gen)
    # random hands against 2 random hands: mean share 1/3
    assert abs(float(eq["share"].mean()) - 1 / 3) < 0.02
    assert torch.allclose(eq["share"], (eq["eqA"] + eq["eqB"]) / 2)
    assert bool((eq["scoop"] <= torch.minimum(eq["eqA"], eq["eqB"]) + 1e-12).all())
    # quads on board A with a straight flush draw: dominant on A
    strong = mc_equity(torch.as_tensor(parse_cards("AhAdKsQsJs"))[None],
                       torch.as_tensor(parse_flops("AcAs2d/Ts9s3h"))[None], 3, 500, gen)
    assert float(strong["eqA"]) > 0.97 and float(strong["eqB"]) > 0.35


def test_encode_layout():
    holes = torch.as_tensor(parse_cards("AhKh7c7d2s"))[None].expand(3, 5)
    flops = torch.as_tensor(parse_flops("QhJh4c/9s8s2d"))[None].expand(3, 2, 3)
    cards, roles, ctx = encode(holes, flops, 6, torch.tensor([0, 3, 5]), torch.tensor([0, 5, 22]))
    assert cards.shape == (3, 11) and ctx.shape == (3, CTX_DIM)
    assert roles.tolist() == [0] * 5 + [1] * 3 + [2] * 3
    assert cards[0, :5].tolist() == holes[0].tolist()
    assert ctx[:, 4].tolist() == [1, 1, 1]                      # n = 6
    assert ctx[1, 5:11].tolist() == [0, 0, 0, 1, 0, 0]          # seat 3
    assert ctx[0, 11:16].tolist() == [0] * 5                     # seat 0: nothing before
    assert ctx[1, 11:16].tolist() == [1, -1, 1, 0, 0]            # h = 5 = bets by seats 0 and 2
    assert ctx[2, 11:16].tolist() == [-1, 1, 1, -1, 1]           # h = 22 = 0b10110
    assert ctx[:, 16].tolist() == [0, 2, 3] and ctx[:, 17].tolist() == [5, 2, 0]
    with pytest.raises(ValueError):
        encode(holes[:1], flops[:1], 3, 1, 2)                    # h past 2^seat


class _Const:
    name = "const"

    def __init__(self, p):
        self.p = p

    def prob_bet(self, holes, flops, n, seat, h):
        return torch.full((holes.shape[0],), self.p + 0.01 * seat + 0.001 * h)

    def save(self, d):
        from pathlib import Path
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / "policy.json").write_text(json.dumps({"kind": f"{__name__}:_Const", "p": self.p}))


def test_profile_tensor_and_save_load(tmp_path):
    n = 4
    holes = torch.zeros(2, n, 5, dtype=torch.long)
    flops = torch.zeros(2, 2, 3, dtype=torch.long)
    P = profile_tensor(_Const(0.3), holes, flops, n)
    assert P.shape == (2, n, 8)
    assert torch.isclose(P[0, 2, 3], torch.tensor(0.3 + 0.02 + 0.003))
    assert float(P[0, 3, 0]) == 1.0 and float(P[0, 1, 2:].abs().sum()) == 0
    Pl = profile_tensor([_Const(0.1), _Const(0.2), _Const(0.3), _Const(0.4)], holes, flops, n)
    assert torch.isclose(Pl[1, 1, 1], torch.tensor(0.2 + 0.01 + 0.001))
    save_policy(_Const(0.3), tmp_path / "p")
    with pytest.raises(ValueError):  # only cucurucho classes load
        load_policy(tmp_path / "p")
