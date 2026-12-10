"""Brute force over the 2^n action vectors of one Cucurucho betting round (DESIGN.md conventions).

Seats 0..n-1 act in order. Seat k at history h (bit j of h = seat j bet) bets with probability P[b, k, h].
Seat n-1 at h = 0 (everyone before it folded) wins without acting: its bet probability there is 1. The
final bettor set S is the action vector itself (the no-contest seat counts as a bettor), and
    u_i(S) = W[S, i] (n + n|S|) - 1 - n [i in S].
This is the slow, obviously correct reference for core's profile.action_values; nothing here is fast.
"""
from __future__ import annotations

import numpy as np


def payoff_table(W, n: int) -> np.ndarray:
    """U [B, 2^n, n]: each seat's payoff for each final bettor set S (row S = 0 is never reached; zeros)."""
    W = np.asarray(W, dtype=np.float64)
    S = np.arange(2 ** n)
    member = (S[:, None] >> np.arange(n)[None, :]) & 1
    pot = n + n * member.sum(1)
    U = W * pot[None, :, None] - 1.0 - n * member[None, :, :]
    U[:, 0, :] = 0.0
    return U


def action_factors(P, n: int, z: int) -> np.ndarray:
    """f [B, n]: probability that each seat takes its action in action vector z (bit j = seat j bets)."""
    P = np.asarray(P, dtype=np.float64)
    f = np.empty((P.shape[0], n))
    for j in range(n):
        h, a = z & ((1 << j) - 1), (z >> j) & 1
        if j == n - 1 and h == 0:
            f[:, j] = float(a)  # no contest: seat n-1 "bets" with probability 1
        else:
            p = P[:, j, h]
            f[:, j] = p if a else 1.0 - p
    return f


def enumerate_values(W, P, n: int):
    """(Q [B, n, 2^(n-1), 2], reach [B, n, 2^(n-1)], V [B, n]) by explicit enumeration.

    Q[b, k, h, a]: seat k's expected payoff given history h was reached and seat k plays a (0 fold, 1 bet),
    the later seats following P. reach[b, k, h]: probability of h under the earlier seats' P. V[b, k]: seat
    k's expected payoff under P. Entries with h >= 2^k are 0. At seat n-1, h = 0 there is no decision:
    both actions get the no-contest payoff.
    """
    W = np.asarray(W, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    B, H = W.shape[0], 2 ** (n - 1)
    U = payoff_table(W, n)
    Q = np.zeros((B, n, H, 2))
    reach = np.zeros((B, n, H))
    V = np.zeros((B, n))
    for z in range(1, 2 ** n):  # z = 0 (everyone folds) has probability 0
        f = action_factors(P, n, z)
        u = U[:, z, :]
        V += f.prod(1)[:, None] * u
        for k in range(n):
            h, a = z & ((1 << k) - 1), (z >> k) & 1
            Q[:, k, h, a] += f[:, k + 1:].prod(1) * u[:, k]
            reach[:, k, h] = f[:, :k].prod(1)
    Q[:, n - 1, 0, 0] = Q[:, n - 1, 0, 1]
    return Q, reach, V
