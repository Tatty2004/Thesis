"""SmallDeckHU: the 21-card heads-up gate game (PLAN.md gate 1), solved exactly.

Deck: ranks 8..A x suits c, d, h (21 cards). One fixed flop pair (default AcKdQh/JcTd9h) leaves 15 cards:
seat 0 holds one of C(15,5) = 3,003 hands, seat 1 one of the C(10,5) = 252 hands disjoint from it, and the
5 cards left give C(5,2) C(3,2) = 30 runouts (turn+river on A, then on B), all enumerated.

Seat 0's pot share is W0 = (E[share on A] + E[share on B]) / 2. Each board's expectation depends only on
the two cards that land on it, and over the 30 runouts each of the C(5,2) = 10 pairs lands on A (and on B)
equally often, so each board is averaged over its 10 pairs. (Tests check W0 against core's deal_tables.)

    g = SmallDeckHU()
    g.game            HUGame over the 756,756 equally likely deals
    g.sample(B, gen)  Deals (holes, flops, exact W)
    g.solve()         (TablePolicy of the LP equilibrium, game value for seat 0)
    g.exploitability(policy) -> float (antes per hand, exact)
    g.baselines()     exploitability of always-bet, 50/50 and the 1/3-equity threshold
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

from ..cards import parse_flops, small_deck
from ..deals import Deals
from ..evaluator import plo_value
from .hu import HUGame
from .table import TablePolicy, read_table


def _share(a, b):
    return np.where(a > b, 1.0, np.where(a == b, 0.5, 0.0))


class SmallDeckHU:
    n = 2
    device = torch.device("cpu")

    def __init__(self, flops: str = "AcKdQh/JcTd9h", ranks="89TJQKA", suits="cdh"):
        self.flops_str = flops
        self.flops = parse_flops(flops)
        self.deck = small_deck(ranks, suits)
        fl = set(self.flops.ravel().tolist())
        if not fl <= set(self.deck.tolist()):
            raise ValueError("flops must use deck cards")
        local = np.array([c for c in self.deck if c not in fl], dtype=np.int64)
        L = len(local)
        self.local = local
        combos = np.array(list(combinations(range(L), 5)), dtype=np.int64)       # local positions
        self.hands = local[combos]                                                 # [NH, 5] cards
        hm = (np.int64(1) << combos).sum(1)                                         # 15-bit masks
        NH = len(combos)
        where = np.full(1 << L, -1, dtype=np.int64)
        where[hm] = np.arange(NH)
        # board values for every (hand, pair of local cards not in the hand)
        pairs = np.array(list(combinations(range(L), 2)), dtype=np.int64)
        pid = np.full((L, L), -1, dtype=np.int64)
        pid[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
        pm = (np.int64(1) << pairs).sum(1)
        hi, pi = np.nonzero((hm[:, None] & pm[None, :]) == 0)
        V = []
        for b in range(2):
            board = np.concatenate([np.broadcast_to(self.flops[b], (len(hi), 3)), local[pairs[pi]]], 1)
            v = np.full((NH, len(pairs)), -1, dtype=np.int32)
            v[hi, pi] = plo_value(self.hands[hi], board)
            V.append(v)
        # deals: disjoint (i, j)
        I, J = np.nonzero((hm[:, None] & hm[None, :]) == 0)
        rem = combos[where[((1 << L) - 1) ^ hm[I] ^ hm[J]]]                         # [D, 5] local positions
        rp = np.array(list(combinations(range(5), 2)), dtype=np.int64)              # 10 pairs of the 5
        P = pid[rem[:, rp[:, 0]], rem[:, rp[:, 1]]]                                 # [D, 10]
        W0 = np.zeros(len(I))
        for v in V:
            W0 += 0.5 * _share(v[I[:, None], P], v[J[:, None], P]).mean(1)
        self.I, self.J, self.W0 = I, J, W0
        self.game = HUGame(I, J, W0, NH, NH)
        self._solution = None

    @property
    def num_deals(self) -> int:
        return len(self.I)

    def deal_W(self, idx) -> torch.Tensor:
        w0 = torch.as_tensor(self.W0[idx], dtype=torch.float32)
        W = torch.zeros(len(w0), 4, 2)
        W[:, 1, 0] = 1
        W[:, 2, 1] = 1
        W[:, 3, 0], W[:, 3, 1] = w0, 1 - w0
        return W

    def sample(self, B: int, gen: torch.Generator | None = None) -> Deals:
        idx = torch.randint(self.num_deals, (B,), generator=gen).numpy()
        holes = torch.as_tensor(np.stack([self.hands[self.I[idx]], self.hands[self.J[idx]]], 1))
        flops = torch.as_tensor(self.flops)[None].expand(B, 2, 3).clone()
        return Deals(holes, flops, self.deal_W(idx))

    def solve(self):
        if self._solution is None:
            r = self.game.solve_lp()
            probs = np.zeros((2, 2, len(self.hands)))
            probs[0, 0] = r["x"]
            probs[1, 1] = r["y"]
            probs[1, 0] = 1.0
            self._solution = (TablePolicy(2, self.hands, probs, name="small_hu_lp"), r["value0"], r)
        return self._solution[0], self._solution[1]

    def tables(self, policy):
        x = read_table(policy, self.hands, self.flops, 2, 0)[0].numpy()
        y = read_table(policy, self.hands, self.flops, 2, 1)[1].numpy()
        return x, y

    def evaluate(self, policy) -> dict:
        return self.game.evaluate(*self.tables(policy))

    def exploitability(self, policy) -> float:
        return self.evaluate(policy)["exploitability"]

    def baselines(self) -> dict:
        g = self.game
        eq0 = np.bincount(self.I, weights=self.W0, minlength=len(self.hands)) / np.maximum(g.p0 * len(self.I), 1)
        eq1 = np.bincount(self.J, weights=1 - self.W0, minlength=len(self.hands)) / np.maximum(g.p1 * len(self.I), 1)
        one = np.ones(len(self.hands))
        return {"always_bet": g.exploitability(one, one),
                "random_50_50": g.exploitability(0.5 * one, 0.5 * one),
                "equity_1_3": g.exploitability((eq0 >= 1 / 3).astype(float), (eq1 >= 1 / 3).astype(float))}
