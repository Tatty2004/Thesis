"""Exact values of a strategy profile on given deals: one pass over the 2^n action vectors.

Seat k acts once, after seeing history h in [0, 2^k) (bit j set = seat j bet). An action vector z
(bit k set = seat k bet) is a complete play. Its probability is the product of each seat's choice
probability at the history it saw. Seat n-1 at h = 0 (everyone before folded) has no decision and
wins the pot: it is treated as a bet with probability 1, and its two "action values" are equal.

    action_values(W, P) -> Q [B, n, 2^(n-1), 2], reach [B, n, 2^(n-1)], V [B, n]

Q[b, k, h, a]: expected payoff to seat k, given history h reached and seat k plays a (0 fold, 1 bet),
with every later seat following P. reach[b, k, h]: probability of history h from the earlier seats'
P. V[b, k]: seat k's expected payoff under P. Entries with h >= 2^k are 0.
Any device and float dtype (the dtype of W).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .rules import payoffs


@lru_cache(maxsize=None)
def _tables(n: int):
    Z = 2 ** n
    z = np.arange(Z)
    bits = (z[:, None] >> np.arange(n)[None, :]) & 1                       # [Z, n] action of seat k
    hist = z[:, None] & ((1 << np.arange(n))[None, :] - 1)                 # [Z, n] history seat k saw
    forced = hist[:, n - 1] == 0                                            # earlier seats all folded
    S = z.copy()
    S[forced] = 1 << (n - 1)                                                # terminal bettor set
    flat = z[:, None] & ((1 << (np.arange(n) + 1))[None, :] - 1)           # [Z, n] = h + a 2^k
    H = 2 ** (n - 1)
    # Q[k, h, a] <- Qflat[k, h + a 2^k] for h < 2^k
    qmap = np.zeros((n, H, 2), dtype=np.int64)
    qvalid = np.zeros((n, H), dtype=bool)
    for k in range(n):
        for h in range(2 ** k):
            qmap[k, h, 0] = h
            qmap[k, h, 1] = h + 2 ** k
            qvalid[k, h] = True
    return bits, hist, forced, S, flat, qmap, qvalid


def action_values(W: torch.Tensor, P: torch.Tensor):
    W = torch.as_tensor(W)
    B, NS, n = W.shape
    H = 2 ** (n - 1)
    P = torch.as_tensor(P, dtype=W.dtype, device=W.device)
    if NS != 2 ** n or P.shape != (B, n, H):
        raise ValueError(f"W [B, 2^n, n] and P [B, n, 2^(n-1)] expected, got {tuple(W.shape)}, {tuple(P.shape)}")
    dev = W.device
    bits, hist, forced, S, flat, qmap, qvalid = (torch.as_tensor(x, device=dev) for x in _tables(n))
    Z = 2 ** n
    U = payoffs(W, n)                                                       # [B, Z(S), n]
    p = torch.gather(P, 2, hist.T[None].expand(B, n, Z)).transpose(1, 2)    # [B, Z, n] bet prob at h_k(z)
    p = p.clone()
    p[:, forced, n - 1] = 1.0
    a = torch.where(bits[None].bool(), p, 1.0 - p)                          # prob of z's action at seat k
    u = U[:, S, :]                                                          # [B, Z, n] payoff of play z
    ones = torch.ones(B, Z, 1, dtype=W.dtype, device=dev)
    head = torch.cumprod(torch.cat([ones, a[:, :, :-1]], 2), 2)             # prod_{j<k}
    rev = torch.cumprod(torch.cat([ones, a.flip(2)[:, :, :-1]], 2), 2)      # prod over the last seats
    tail = rev.flip(2)                                                      # prod_{j>k}
    prob = head[:, :, -1] * a[:, :, -1]                                     # [B, Z]
    V = (prob[:, :, None] * u).sum(1)
    contrib = (tail * u).transpose(1, 2)                                    # [B, n, Z]
    Qflat = torch.zeros(B, n, Z, dtype=W.dtype, device=dev)
    Qflat.scatter_add_(2, flat.T[None].expand(B, n, Z), contrib)
    Q = torch.gather(Qflat, 2, qmap.reshape(1, n, 2 * H).expand(B, n, 2 * H)).reshape(B, n, H, 2)
    Q = Q * qvalid[None, :, :, None]
    # reach of history h at seat k: the earlier seats' probabilities along z = h
    hz = torch.arange(H, device=dev)
    reach = head[:, hz, :].transpose(1, 2) * qvalid[None]                  # [B, n, H]
    return Q, reach, V
