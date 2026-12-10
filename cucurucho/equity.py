"""Monte Carlo equity of one hand on both boards against random opponents.

mc_equity(holes [B,5], flops [B,2,3], n_opp, samples, gen) -> dict of float [B]:
    eqA, eqB  expected share of that board's half-pot (ties split), as a fraction of the half (0..1)
    scoop     probability of winning both halves outright (no tie)
    share     expected fraction of the whole pot when everyone is in = (eqA + eqB) / 2
Each sample draws n_opp opponent hands and one runout (turn, river on each board) from the cards left.
"""
from __future__ import annotations

import torch

from .deals import random_cards


def _values(hole, board):
    if hole.is_cuda:
        from .evaluator_torch import plo_value_t
        return plo_value_t(hole, board)
    from .evaluator import plo_value
    return torch.from_numpy(plo_value(hole.numpy(), board.numpy()))


def mc_equity(holes, flops, n_opp: int, samples: int = 256, gen=None) -> dict:
    holes = torch.as_tensor(holes).long()
    dev = holes.device
    flops = torch.as_tensor(flops, device=dev).long()
    B = holes.shape[0]
    used = torch.cat([holes, flops.reshape(B, 6)], 1)[:, None, :].expand(B, samples, 11).reshape(-1, 11)
    k = 5 * n_opp + 4
    c = random_cards(B * samples, k, gen, device=dev, avoid=used).reshape(B, samples, k)
    opp = c[..., : 5 * n_opp].reshape(B, samples, n_opp, 5)
    ro = c[..., 5 * n_opp:]
    hands = torch.cat([holes[:, None, None, :].expand(B, samples, 1, 5), opp], 2)  # hero is index 0
    m = n_opp + 1
    shares, wins = [], []
    for board, cards in ((0, ro[..., 0:2]), (1, ro[..., 2:4])):
        full = torch.cat([flops[:, None, board, :].expand(B, samples, 3), cards], -1)
        v = _values(hands.reshape(-1, 5), full[:, :, None, :].expand(B, samples, m, 5).reshape(-1, 5))
        v = v.reshape(B, samples, m).to(dev)
        best = v.amax(-1)
        top = v == best[..., None]
        cnt = top.sum(-1)
        shares.append((top[..., 0].double() / cnt).mean(1))
        wins.append(top[..., 0] & (cnt == 1))
    eqA, eqB = shares
    return dict(eqA=eqA, eqB=eqB, scoop=(wins[0] & wins[1]).double().mean(1), share=(eqA + eqB) / 2)
