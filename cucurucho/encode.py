"""The one infoset encoding every network uses.

encode(holes [B,5], flops [B,2,3], n, seat, h) -> (cards [B,11] long, roles [11] long, ctx [B,18] float)
    cards: 5 hole, flop A (3), flop B (3) as given; roles 0 hole, 1 flop A, 2 flop B.
    ctx columns:
        0..4    one-hot n (2..6)
        5..10   one-hot seat (0..5)
        11..15  earlier actions, slot j for seat j < seat: +1 bet, -1 fold; 0 for j >= seat
        16      number of earlier bettors
        17      number of seats still to act after this one (n - 1 - seat)
n, seat, h are ints or [B] tensors. Everything is on the device of holes.
"""
from __future__ import annotations

import torch

CTX_DIM = 18
ROLES = torch.tensor([0] * 5 + [1] * 3 + [2] * 3, dtype=torch.long)


def encode(holes, flops, n, seat, h):
    holes = torch.as_tensor(holes).long().reshape(-1, 5)
    dev = holes.device
    B = holes.shape[0]
    flops = torch.as_tensor(flops, device=dev).long().reshape(B, 6)
    n_t = torch.as_tensor(n, device=dev).long().expand(B)
    s_t = torch.as_tensor(seat, device=dev).long().expand(B)
    h_t = torch.as_tensor(h, device=dev).long().expand(B)
    if bool(((n_t < 2) | (n_t > 6)).any()) or bool(((s_t < 0) | (s_t >= n_t)).any()):
        raise ValueError("need 2 <= n <= 6 and 0 <= seat < n")
    if bool(((h_t < 0) | (h_t >= (1 << s_t))).any()):
        raise ValueError("history h must be in [0, 2^seat)")
    cards = torch.cat([holes, flops], 1)
    ar = torch.arange(B, device=dev)
    ctx = torch.zeros(B, CTX_DIM, device=dev)
    ctx[ar, n_t - 2] = 1.0
    ctx[ar, 5 + s_t] = 1.0
    j = torch.arange(5, device=dev)
    earlier = j[None, :] < s_t[:, None]
    bet = ((h_t[:, None] >> j[None, :]) & 1) == 1
    ctx[:, 11:16] = torch.where(earlier, torch.where(bet, 1.0, -1.0), 0.0)
    ctx[:, 16] = (bet & earlier).sum(1).float()
    ctx[:, 17] = (n_t - 1 - s_t).float()
    return cards, ROLES.to(dev), ctx
