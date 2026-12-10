"""Bucketers: map a seat's hand (and the flops) to a bucket id, the abstraction of model C.

JointEquityBucketer  the thesis's joint equity bucketing applied to Cucurucho: a quantile grid on
                     (equity on board A, equity on board B) against n-1 random hands, optionally times
                     a few quantile bins of the scoop probability. Edges are fitted on a large sample
                     of hands for one table size n. The same edges serve both boards, so swapping the
                     boards maps bucket (a, b) to (b, a).
HandIndexBucketer    one bucket per hole-card set drawn from a fixed card list: no abstraction, for the
                     small exact games (validation of the CFR code against exact equilibria).

Both are callables: bucketer(holes [B,5], flops [B,2,3]) -> LongTensor [B] of ids in
[0, num_buckets), and round-trip through to_dict / bucketer_from_dict (JSON-able).
"""
from __future__ import annotations

from math import comb

import numpy as np
import torch

from cucurucho.features import equity_features, feature_index


def _quantile_edges(x: torch.Tensor, bins: int, max_points: int = 4_000_000, seed: int = 0) -> torch.Tensor:
    """bins-1 inner edges at the 1/bins, 2/bins, ... quantiles of x (a subsample if x is huge)."""
    x = x.detach().float().flatten().cpu()
    if x.numel() > max_points:
        g = torch.Generator().manual_seed(seed)
        x = x[torch.randint(x.numel(), (max_points,), generator=g)]
    q = np.quantile(x.numpy().astype(np.float64), np.arange(1, bins) / bins)
    return torch.tensor(q, dtype=torch.float32)


class JointEquityBucketer:
    kind = "joint_equity"

    def __init__(self, n: int, eq_edges, scoop_edges=None, samples: int = 512, salt: int = 0, deck=None):
        self.n = int(n)
        self.eq_edges = torch.as_tensor(eq_edges, dtype=torch.float32).cpu()
        self.scoop_edges = None if scoop_edges is None else torch.as_tensor(scoop_edges, dtype=torch.float32).cpu()
        self.samples, self.salt = int(samples), int(salt)
        self.deck = None if deck is None else [int(c) for c in deck]
        m = self.n - 1
        self.cols = (feature_index(self.n, "eqA", m), feature_index(self.n, "eqB", m), feature_index(self.n, "scoop", m))

    @property
    def nb(self) -> int:
        return self.eq_edges.numel() + 1

    @property
    def ns(self) -> int:
        return 1 if self.scoop_edges is None else self.scoop_edges.numel() + 1

    @property
    def num_buckets(self) -> int:
        return self.nb * self.nb * self.ns

    @property
    def grid(self) -> str:
        return f"{self.nb}x{self.nb}" + (f"x{self.ns}" if self.ns > 1 else "")

    @classmethod
    def fit(cls, F: torch.Tensor, n: int, nb: int, ns: int = 1, samples: int = 512, salt: int = 0, deck=None):
        """Fit edges on features F [N, 4 (n-1)] of a large sample of hands (equity_features columns)."""
        m = n - 1
        eqA, eqB = F[:, feature_index(n, "eqA", m)], F[:, feature_index(n, "eqB", m)]
        eq_edges = _quantile_edges(torch.cat([eqA, eqB]), nb)
        scoop_edges = _quantile_edges(F[:, feature_index(n, "scoop", m)], ns) if ns > 1 else None
        return cls(n, eq_edges, scoop_edges, samples=samples, salt=salt, deck=deck)

    def bucket_from_features(self, F: torch.Tensor) -> torch.Tensor:
        e = self.eq_edges.to(F.device)
        a = torch.bucketize(F[:, self.cols[0]].float().contiguous(), e)
        b = torch.bucketize(F[:, self.cols[1]].float().contiguous(), e)
        c = a * self.nb + b
        if self.ns > 1:
            c = c * self.ns + torch.bucketize(F[:, self.cols[2]].float().contiguous(), self.scoop_edges.to(F.device))
        return c

    def features(self, holes, flops) -> torch.Tensor:
        return equity_features(holes, flops, self.n, samples=self.samples, salt=self.salt, deck=self.deck)

    def __call__(self, holes, flops) -> torch.Tensor:
        return self.bucket_from_features(self.features(holes, flops))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "n": self.n, "eq_edges": self.eq_edges.tolist(),
                "scoop_edges": None if self.scoop_edges is None else self.scoop_edges.tolist(),
                "samples": self.samples, "salt": self.salt, "deck": self.deck}


class HandIndexBucketer:
    """Colex rank of the hole cards' positions in `cards`: one bucket per possible hand."""
    kind = "hand_index"

    def __init__(self, cards):
        self.cards = sorted(int(c) for c in cards)
        self.L = len(self.cards)
        pos = torch.full((52,), -1, dtype=torch.long)
        pos[torch.tensor(self.cards)] = torch.arange(self.L)
        self.pos = pos
        self.binom = torch.tensor([[comb(p, i) for i in range(6)] for p in range(self.L + 1)], dtype=torch.long)

    @property
    def num_buckets(self) -> int:
        return comb(self.L, 5)

    @property
    def grid(self) -> str:
        return f"hand{self.num_buckets}"

    def __call__(self, holes, flops=None) -> torch.Tensor:
        holes = torch.as_tensor(holes, dtype=torch.long)
        p = self.pos.to(holes.device)[holes]
        if bool((p < 0).any()):
            raise ValueError("a hole card is not in the bucketer's card list")
        p = p.sort(-1).values
        binom = self.binom.to(holes.device)
        return sum(binom[p[:, i], i + 1] for i in range(5))

    def to_dict(self) -> dict:
        return {"kind": self.kind, "cards": self.cards}


def bucketer_from_dict(d: dict):
    if d["kind"] == JointEquityBucketer.kind:
        return JointEquityBucketer(d["n"], d["eq_edges"], d.get("scoop_edges"), samples=d["samples"],
                                   salt=d["salt"], deck=d.get("deck"))
    if d["kind"] == HandIndexBucketer.kind:
        return HandIndexBucketer(d["cards"])
    raise ValueError(f"unknown bucketer kind {d['kind']!r}")
