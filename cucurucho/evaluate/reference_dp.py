"""Brute-force action values (an independent check of core's `profile.action_values`; slow, for tests).

Enumerates the 2^n action vectors z (bit j = seat j bets) one by one. Seat n-1 facing h = 0 (everyone
before it folded) has no decision: it wins the pot (bettor set {n-1}). Payoff
u_i(S) = W[S, i] (n + n|S|) - 1 - n [i in S] (DESIGN.md).
"""
from __future__ import annotations

import torch


def payoffs(W: torch.Tensor, n: int) -> torch.Tensor:
    """U [B, 2^n, n] from W [B, 2^n, n]."""
    S = torch.arange(2 ** n, device=W.device)
    member = ((S[:, None] >> torch.arange(n, device=W.device)[None, :]) & 1).to(W.dtype)  # [2^n, n]
    size = member.sum(1)  # [2^n]
    pot = n + n * size
    return W * pot[None, :, None] - 1.0 - n * member[None]


def ref_action_values(W: torch.Tensor, P: torch.Tensor):
    """(Q [B, n, 2^(n-1), 2], reach [B, n, 2^(n-1)], V [B, n]) by enumeration, float64."""
    B, NS, n = W.shape
    H = 2 ** (n - 1)
    W = W.double()
    P = P.double()
    U = payoffs(W, n)
    Q = torch.zeros(B, n, H, 2, dtype=torch.float64, device=W.device)
    reach = torch.zeros(B, n, H, dtype=torch.float64, device=W.device)
    V = torch.zeros(B, n, dtype=torch.float64, device=W.device)
    for z in range(2 ** n):
        bits = [(z >> j) & 1 for j in range(n)]
        forced = all(b == 0 for b in bits[: n - 1])  # seat n-1 wins without acting
        if forced and bits[n - 1] == 0:
            continue  # not a separate outcome: the forced seat counts as a bettor (z with bit n-1 set)
        S = z
        probs = []  # per seat, prob of its action in z given its history
        for j in range(n):
            h = z & ((1 << j) - 1)
            if j == n - 1 and h == 0:
                probs.append(torch.ones(B, dtype=torch.float64, device=W.device))
            else:
                pj = P[:, j, h]
                probs.append(pj if bits[j] else 1.0 - pj)
        total = torch.ones(B, dtype=torch.float64, device=W.device)
        for pr in probs:
            total = total * pr
        V += total[:, None] * U[:, S, :]
        for k in range(n):
            h = z & ((1 << k) - 1)
            before = torch.ones(B, dtype=torch.float64, device=W.device)
            for j in range(k):
                before = before * probs[j]
            after = torch.ones(B, dtype=torch.float64, device=W.device)
            for j in range(k + 1, n):
                after = after * probs[j]
            a = bits[k]
            Q[:, k, h, a] += after * U[:, S, k]
            if k == n - 1 and h == 0:
                Q[:, k, h, 0] += after * U[:, S, k]  # no decision: both 'actions' are the forced win
    for k in range(n):
        for h in range(2 ** k):
            r = torch.ones(B, dtype=torch.float64, device=W.device)
            for j in range(k):
                hj = h & ((1 << j) - 1)
                pj = torch.ones(B, dtype=torch.float64, device=W.device) if (j == n - 1 and hj == 0) else P[:, j, hj]
                r = r * (pj if (h >> j) & 1 else 1.0 - pj)
            reach[:, k, h] = r
    return Q, reach, V


def random_W(B: int, n: int, gen: torch.Generator | None = None, dtype=torch.float64) -> torch.Tensor:
    """A valid random deal table: each nonempty S splits 1 among its members (singletons get 1)."""
    S = torch.arange(2 ** n)
    member = ((S[:, None] >> torch.arange(n)[None, :]) & 1).to(dtype)
    x = torch.rand(B, 2 ** n, n, generator=gen, dtype=dtype) * member[None]
    # some exact ties / zero shares, like real showdowns
    x = torch.where(torch.rand(B, 2 ** n, n, generator=gen, dtype=dtype) < 0.3, torch.zeros_like(x), x)
    best = (x == x.max(-1, keepdim=True).values) & (member[None] > 0)
    x = torch.where(x.sum(-1, keepdim=True) > 0, x, best.to(dtype))
    W = x / x.sum(-1, keepdim=True).clamp_min(1e-300)
    W[:, 0] = 0
    return W
