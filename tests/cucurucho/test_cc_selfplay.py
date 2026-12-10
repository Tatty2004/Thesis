"""Self-play learners (cucurucho/selfplay) on a toy game with exact NashConv.

ToyGame: n players, each holds one of `hands` hands independently and uniformly (no card removal between
players), fixed flops, hidden per-board strengths; W follows DESIGN.md's convention. Small enough to grade
exactly by enumerating every hand tuple with the exact dynamic program."""
from __future__ import annotations

import itertools
import math
import sys
import types
from dataclasses import dataclass

import pytest
import torch

# ---- temporary stand-ins for core modules that haven't landed yet (deleted once they have) -------------------
try:
    from cucurucho.profile import action_values  # noqa: F401
except Exception:  # pragma: no cover - only before core M2
    def _ref_action_values(W, P):
        B, S2, n = W.shape
        H = 2 ** (n - 1)
        sizes = torch.tensor([bin(s).count("1") for s in range(S2)], dtype=W.dtype, device=W.device)
        member = torch.tensor([[(s >> i) & 1 for i in range(n)] for s in range(S2)], dtype=W.dtype, device=W.device)
        U = W * (n + n * sizes)[None, :, None] - 1 - n * member[None]
        low = 2 ** (n - 1) - 1

        def eff(z):
            return 2 ** (n - 1) if (z & low) == 0 else z

        def pi(j, z):
            h = z & (2 ** j - 1)
            if j == n - 1 and h == 0:
                return torch.ones(B, dtype=W.dtype, device=W.device) if (z >> j) & 1 else torch.zeros(B, dtype=W.dtype, device=W.device)
            p = P[:, j, h]
            return p if (z >> j) & 1 else 1 - p

        Q = torch.zeros(B, n, H, 2, dtype=W.dtype, device=W.device)
        reach = torch.zeros(B, n, H, dtype=W.dtype, device=W.device)
        V = torch.zeros(B, n, dtype=W.dtype, device=W.device)
        for z in range(2 ** n):
            full = torch.ones(B, dtype=W.dtype, device=W.device)
            for j in range(n):
                full = full * pi(j, z)
            V += full[:, None] * U[:, eff(z)]
            for k in range(n):
                h, a = z & (2 ** k - 1), (z >> k) & 1
                later = torch.ones(B, dtype=W.dtype, device=W.device)
                for j in range(k + 1, n):
                    later = later * pi(j, z)
                Q[:, k, h, a] += later * U[:, eff(z), k]
        for k in range(n):
            for h in range(2 ** k):
                r = torch.ones(B, dtype=W.dtype, device=W.device)
                for j in range(k):
                    p = P[:, j, h & (2 ** j - 1)]
                    r = r * (p if (h >> j) & 1 else 1 - p)
                reach[:, k, h] = r
        # the no-contest slot: folding there is not an option; both entries hold the forced value
        Q[:, n - 1, 0, 0] = Q[:, n - 1, 0, 1]
        return Q, reach, V

    sys.modules["cucurucho.profile"] = types.SimpleNamespace(action_values=_ref_action_values)

try:
    from cucurucho.encode import encode  # noqa: F401
except Exception:  # pragma: no cover - only before core M3
    def _stub_encode(holes, flops, n, seat, h):
        holes = torch.as_tensor(holes).long().reshape(-1, 5)
        B = holes.shape[0]
        flops = torch.as_tensor(flops).long().reshape(B, 6)
        cards = torch.cat([holes, flops], 1)
        roles = torch.tensor([0] * 5 + [1] * 3 + [2] * 3)
        n_t = torch.as_tensor(n).long().expand(B)
        s_t = torch.as_tensor(seat).long().expand(B)
        h_t = torch.as_tensor(h).long().expand(B)
        ctx = torch.zeros(B, 18)
        ctx[torch.arange(B), n_t - 2] = 1
        ctx[torch.arange(B), 5 + s_t] = 1
        for j in range(5):
            on = j < s_t
            ctx[:, 11 + j] = torch.where(on, torch.where((h_t >> j) & 1 == 1, 1.0, -1.0), 0.0)
        ctx[:, 16] = sum(((h_t >> j) & 1).float() * (j < s_t).float() for j in range(5))
        ctx[:, 17] = (n_t - 1 - s_t).float()
        return cards.to(holes.device), roles, ctx.to(holes.device)

    sys.modules["cucurucho.encode"] = types.SimpleNamespace(encode=_stub_encode)

from cucurucho.profile import action_values  # noqa: E402
from cucurucho.selfplay.algos import ALGOS, regret_matching  # noqa: E402
from cucurucho.selfplay.layout import Layout, Reservoir, valid_slots  # noqa: E402
from cucurucho.selfplay.nets import CardSetNet, augment  # noqa: E402
from cucurucho.selfplay.policy_net import NetPolicy  # noqa: E402
from cucurucho.selfplay.train import run  # noqa: E402


@dataclass
class ToyDeals:
    holes: torch.Tensor
    flops: torch.Tensor
    W: torch.Tensor


class ToyGame:
    """n players, `hands` possible hands each (independent), fixed flops; strengths per board with ties."""

    def __init__(self, n: int = 2, hands: int = 12, seed: int = 0, levels: int | None = None):
        g = torch.Generator().manual_seed(seed)
        self.n, self.hands, self.device = n, hands, "cpu"
        self.flop = torch.tensor([[0, 1, 2], [3, 4, 5]])
        pool = torch.arange(6, 52)
        self.cards = torch.stack([pool[torch.randperm(46, generator=g)[:5]] for _ in range(hands)])
        lv = levels or hands
        self.sA = torch.randint(0, lv, (hands,), generator=g)
        self.sB = torch.randint(0, lv, (hands,), generator=g)

    def W_of(self, idx: torch.Tensor) -> torch.Tensor:
        B, n = idx.shape
        W = torch.zeros(B, 2 ** n, n)
        sA, sB = self.sA[idx], self.sB[idx]
        for S in range(1, 2 ** n):
            mem = torch.tensor([(S >> i) & 1 for i in range(n)], dtype=torch.bool)
            for s in (sA, sB):
                v = torch.where(mem[None], s, torch.full_like(s, -1))
                best = v.max(1, keepdim=True).values
                win = (v == best) & mem[None]
                W[:, S] += 0.5 * win.float() / win.sum(1, keepdim=True)
        return W

    def sample(self, B: int, gen: torch.Generator) -> ToyDeals:
        idx = torch.randint(0, self.hands, (B, self.n), generator=gen)
        return ToyDeals(self.cards[idx], self.flop[None].expand(B, 2, 3), self.W_of(idx))

    def nash_conv(self, policy):
        n, Hh = self.n, self.hands
        idx = torch.tensor(list(itertools.product(range(Hh), repeat=n)))
        T = idx.shape[0]
        W = self.W_of(idx)
        H2 = 2 ** (n - 1)
        fl = self.flop[None].expand(Hh, 2, 3)
        table = torch.zeros(n, H2, Hh)
        for k in range(n):
            for h in range(2 ** k):
                table[k, h] = torch.as_tensor(policy.prob_bet(self.cards, fl, n, k, h)).float().cpu()
        P = torch.zeros(T, n, H2)
        for k in range(n):
            P[:, k] = table[k][:, idx[:, k]].T
        Q, reach, V = action_values(W.double(), P.double())
        gains = []
        for k in range(n):
            jq = reach[:, k, :, None] * Q[:, k]  # [T, H2, 2]
            agg = torch.zeros(Hh, H2, 2, dtype=torch.float64).index_add_(0, idx[:, k], jq)
            br = agg.max(-1).values
            if k == n - 1:
                br[:, 0] = agg[:, 0, 1]
            br = br[:, : 2 ** k].sum() / T
            gains.append(float(br - V[:, k].sum() / T))
        return sum(gains), gains

    def exploitability(self, policy):
        return self.nash_conv(policy)[0] / 2


class Uniform:
    name = "uniform"

    def prob_bet(self, holes, flops, n, seat, h):
        return torch.full((torch.as_tensor(holes).reshape(-1, 5).shape[0],), 0.5)


SMALL_NET = {"d": 32, "layers": 1, "heads": 2, "ff": 2, "head_width": 64, "head_layers": 2}


def toy_cfg(kind: str, n: int = 2, iters: int = 300, **algo):
    return {"source": {"kind": "python", "target": f"{__name__}:ToyGame", "args": {"n": n, "hands": 12}},
            "algo": {"kind": kind, **algo},
            "net": SMALL_NET,
            "train": {"iters": iters, "deals_per_iter": 256, "minibatch": 256, "lr": 3e-3, "amp": False,
                      "augment": False, "seed": 0, "probe_every": 0, "export_every": 0, "ckpt_every": 10 ** 9}}


# ---- unit tests ------------------------------------------------------------------------------------------------
def test_valid_slots():
    for n in range(2, 7):
        v = valid_slots(n)
        assert int(v.sum()) == 2 ** n - 2
        assert not v[n - 1, 0]


def test_augment_symmetries():
    g = torch.Generator().manual_seed(0)
    cards = torch.randperm(52, generator=g)[:11][None].repeat(64, 1)
    out = augment(cards, g)
    assert torch.equal(torch.sort(out // 4, 1).values, torch.sort(cards // 4, 1).values)
    for r in range(64):  # board swap maps flop A to flop B as sets; hole ranks are unchanged
        assert torch.equal(out[r, :5] // 4, cards[r, :5] // 4)
        a, b = set((out[r, 5:8] // 4).tolist()), set((out[r, 8:11] // 4).tolist())
        assert {frozenset(a), frozenset(b)} == {frozenset((cards[r, 5:8] // 4).tolist()), frozenset((cards[r, 8:11] // 4).tolist())}
    small = augment(cards % 12 * 4 + (cards % 3), g, suits=(0, 1, 2), swap=False)
    assert int((small % 4).max()) <= 2


def test_reservoir_is_uniform():
    g = torch.Generator().manual_seed(1)
    res = Reservoir(1000, 2, 1, "cpu")
    for b in range(20):
        m = 500
        res.add(torch.zeros(m, 11), torch.zeros(m), torch.full((m, 2, 1), float(b)), torch.ones(m, 2), gen=g)
    assert res.size == 1000 and res.count == 10000
    counts = torch.bincount(res.y[:, 0, 0].long(), minlength=20).float()
    assert counts.min() > 25 and counts.max() < 80  # expectation 50 per batch


def test_regret_matching():
    R = torch.tensor([[1.0, 3.0], [-1.0, 2.0], [-1.0, -2.0], [0.0, 0.0], [2.0, -5.0]])
    assert torch.allclose(regret_matching(R), torch.tensor([0.25, 0.0, 1.0, 0.0, 1.0]))


def test_netpolicy_roundtrip(tmp_path):
    lay = Layout(3)
    net = CardSetNet(ctx_dim=lay.ctx_dim, **SMALL_NET)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.3)
    pol = NetPolicy(net, device="cpu")
    g = ToyGame(3)
    fl = g.flop[None].expand(12, 2, 3)
    p1 = pol.prob_bet(g.cards, fl, 3, 1, 1)
    pol.save(tmp_path / "p")
    p2 = NetPolicy.load(tmp_path / "p", device="cpu").prob_bet(g.cards, fl, 3, 1, 1)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.all(pol.prob_bet(g.cards, fl, 3, 2, 0) == 1)  # no-contest slot


def test_toy_grader_sanity():
    g = ToyGame(2)
    nc, gains = g.nash_conv(Uniform())
    assert nc > 0 and all(x >= -1e-12 for x in gains)


@pytest.mark.parametrize("kind,algo", [
    ("mmd", {"eta": 1.0, "alpha0": 1.0, "alpha_min": 0.01, "alpha_decay_iters": 200, "steps_per_iter": 4}),
    ("fp", {"tau": 0.0, "critic_steps": 4, "avg_steps": 4, "reservoir": 200000}),
    ("sdcfr", {"regret_steps": 4, "avg_steps": 4, "reservoir": 200000, "strategy_reservoir": 200000}),
])
def test_learner_reduces_exploitability_toy_hu(tmp_path, kind, algo):
    g = ToyGame(2)
    base = g.exploitability(Uniform())
    s = run(toy_cfg(kind, 2, 300, **algo), tmp_path / kind, "cpu")
    pol = NetPolicy.load(tmp_path / kind / "policy", device="cpu")
    e = g.exploitability(pol)
    print(kind, "uniform", base, "trained", e, s["deals"])
    assert e < 0.25 * base


def test_learner_reduces_nashconv_toy3(tmp_path):
    g = ToyGame(3)
    base = g.nash_conv(Uniform())[0]
    run(toy_cfg("mmd", 3, 300, eta=1.0, alpha0=1.0, alpha_min=0.01, alpha_decay_iters=200, steps_per_iter=4),
        tmp_path / "m3", "cpu")
    e = g.nash_conv(NetPolicy.load(tmp_path / "m3" / "policy", device="cpu"))[0]
    print("toy3 uniform", base, "mmd", e)
    assert e < 0.3 * base
