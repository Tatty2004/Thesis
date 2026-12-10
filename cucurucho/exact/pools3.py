"""Pools3: the 3-player gate game on disjoint card pools (PLAN.md gate 2), with exact NashConv.

With one fixed flop pair, the other 46 cards are split (seeded) into three 12-card pools, one per seat,
and a 10-card runout pool. Seat s holds one of `hands_per_pool` hands drawn (seeded, without
replacement) from the C(12,5) = 792 hands of its pool. The pools are disjoint, so every combination of
hands is a legal deal and all are equally likely; the turn+river cards of both boards come from the
runout pool, so they never collide with a hand either.

Each board's pot share depends only on the two runout cards that land on it, and every one of the
C(10,2) = 45 pairs is equally likely to land on A (and on B), so W = (mean over 45 pairs on A + mean over
45 pairs on B) / 2, exactly. That gives ThreeGame's W01, W02, W12, W3.

    g = Pools3(hands_per_pool=200, seed=0)
    g.game              ThreeGame (exact values, NashConv, DCFR, FP)
    g.sample(B, gen)    Deals (holes [B,3,5], flops, exact W)
    g.nash_conv(policy | [p0, p1, p2]) -> (total, [gain0, gain1, gain2])
    g.solve(iters)      (TablePolicy of DCFR's average, its NashConv)
    g.baselines()       NashConv of always-bet and 50/50
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

from ..cards import parse_flops
from ..deals import Deals
from ..evaluator import plo_value
from .table import TablePolicy, read_table
from .three import ThreeGame


def _share_vs(vs):
    """vs: list of value arrays broadcast to a common shape [..., P]; returns each one's mean share over P."""
    best = vs[0]
    for v in vs[1:]:
        best = np.maximum(best, v)
    win = [v == best for v in vs]
    cnt = sum(w.astype(np.int32) for w in win)
    return [(w / cnt).mean(-1) for w in win]


class Pools3:
    n = 3
    device = torch.device("cpu")

    def __init__(self, flops: str = "AcKdQh/JcTd9h", hands_per_pool: int = 200, seed: int = 0, chunk: int = 8):
        self.flops_str = flops
        self.flops = parse_flops(flops)
        rng = np.random.default_rng(seed)
        rest = rng.permutation(np.setdiff1d(np.arange(52), self.flops.ravel()))
        self.pools = [np.sort(rest[12 * s: 12 * s + 12]) for s in range(3)]
        self.runout_pool = np.sort(rest[36:46])
        all5 = np.array(list(combinations(range(12), 5)), dtype=np.int64)
        N = int(hands_per_pool)
        self.hand_lists = [self.pools[s][all5[np.sort(rng.choice(len(all5), N, replace=False))]] for s in range(3)]
        pairs = self.runout_pool[np.array(list(combinations(range(10), 2)))]        # [45, 2]
        P = len(pairs)
        # v[s][b]: [N, 45] values of seat s's hands on board b with each runout pair
        v = [[plo_value(np.repeat(self.hand_lists[s], P, 0),
                        np.tile(np.concatenate([np.broadcast_to(self.flops[b], (P, 3)), pairs], 1), (N, 1))
                        ).reshape(N, P) for b in range(2)] for s in range(3)]

        def two(a, b):
            out = np.zeros((N, N))
            for bd in range(2):
                out += 0.5 * _share_vs([v[a][bd][:, None, :], v[b][bd][None, :, :]])[0]
            return out
        W01, W02, W12 = two(0, 1), two(0, 2), two(1, 2)
        W3 = np.zeros((N, N, N, 3))
        for i0 in range(0, N, chunk):
            sl = slice(i0, i0 + chunk)
            for bd in range(2):
                sh = _share_vs([v[0][bd][sl, None, None, :], v[1][bd][None, :, None, :], v[2][bd][None, None, :, :]])
                for s in range(3):
                    W3[sl, :, :, s] += 0.5 * np.broadcast_to(sh[s], W3[sl, :, :, s].shape)
        self.game = ThreeGame(W01, W02, W12, W3)
        self.N = N

    def _W(self, i, j, k) -> torch.Tensor:
        g = self.game
        W = np.zeros((len(i), 8, 3))
        W[:, 1, 0] = W[:, 2, 1] = W[:, 4, 2] = 1
        W[:, 3, 0], W[:, 3, 1] = g.W01[i, j], 1 - g.W01[i, j]
        W[:, 5, 0], W[:, 5, 2] = g.W02[i, k], 1 - g.W02[i, k]
        W[:, 6, 1], W[:, 6, 2] = g.W12[j, k], 1 - g.W12[j, k]
        W[:, 7, :] = g.W3[i, j, k]
        return torch.as_tensor(W, dtype=torch.float32)

    def sample(self, B: int, gen: torch.Generator | None = None) -> Deals:
        idx = torch.randint(self.N, (B, 3), generator=gen).numpy()
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]
        holes = torch.as_tensor(np.stack([self.hand_lists[0][i], self.hand_lists[1][j], self.hand_lists[2][k]], 1))
        flops = torch.as_tensor(self.flops)[None].expand(B, 2, 3).clone()
        return Deals(holes, flops, self._W(i, j, k))

    def profile(self, policy) -> list[np.ndarray]:
        pols = list(policy) if isinstance(policy, (list, tuple)) else [policy] * 3
        out = []
        for s in range(3):
            t = read_table(pols[s], self.hand_lists[s], self.flops, 3, s).numpy()   # [2^s, N]
            x = np.zeros((self.N, 4))
            x[:, : 2 ** s] = t.T
            out.append(x)
        return out

    def nash_conv(self, policy):
        ev = self.game.evaluate(self.profile(policy))
        return ev["nash_conv"], ev["gains"]

    def table_policy(self, profile, name: str = "pools3") -> TablePolicy:
        hands = np.concatenate(self.hand_lists)
        probs = np.zeros((3, 4, 3 * self.N))
        for s in range(3):
            probs[s, :, s * self.N:(s + 1) * self.N] = np.asarray(profile[s]).T
        return TablePolicy(3, hands, probs, name=name)

    def solve(self, iters: int = 3000):
        r = self.game.dcfr(iters=iters, check_every=max(1, iters // 10))
        return self.table_policy(r["profile"], "pools3_dcfr"), r["nash_conv"]

    def baselines(self) -> dict:
        N = self.N
        return {"always_bet": self.game.nash_conv([np.ones((N, 4))] * 3),
                "random_50_50": self.game.nash_conv([np.full((N, 4), 0.5)] * 3)}
