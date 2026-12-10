"""PLO5 hand values in torch (any device; built for the GPU). Same numbers as evaluator.plo_value.

plo_value_t(hole LongTensor[..., 5], board LongTensor[..., 5]) -> IntTensor[...]: for each of the
10 hole pairs x 10 board triples, sort the 5 cards, take the colex index and look the class up in
evaluator.table() (moved to the device once). Batches are chunked to bound memory.
"""
from __future__ import annotations

import torch

from . import evaluator

_CACHE: dict = {}


def _consts(device: torch.device):
    key = str(device)
    if key not in _CACHE:
        _CACHE[key] = (torch.as_tensor(evaluator.table(), device=device),
                       torch.as_tensor(evaluator.BINOM, device=device),
                       torch.as_tensor(evaluator.HOLE_PAIRS, device=device),
                       torch.as_tensor(evaluator.BOARD_TRIPLES, device=device))
    return _CACHE[key]


def _plo_flat(hole: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    tab, binom, hp, bt = _consts(hole.device)
    N = hole.shape[0]
    pairs = hole[:, hp]                                    # [N, 10, 2]
    trips = board[:, bt]                                   # [N, 10, 3]
    five = torch.cat([pairs[:, :, None, :].expand(N, 10, 10, 2),
                      trips[:, None, :, :].expand(N, 10, 10, 3)], -1)
    s = torch.sort(five, -1).values
    idx = (binom[s[..., 0], 1] + binom[s[..., 1], 2] + binom[s[..., 2], 3]
           + binom[s[..., 3], 4] + binom[s[..., 4], 5])
    return tab[idx].reshape(N, 100).amax(-1)


def plo_value_t(hole, board, chunk: int = 1 << 18) -> torch.Tensor:
    hole = torch.as_tensor(hole).long()
    board = torch.as_tensor(board, device=hole.device).long()
    if hole.shape[-1] != 5 or board.shape[-1] != 5:
        raise ValueError("hole and board need 5 cards each (last axis)")
    shape = torch.broadcast_shapes(hole.shape[:-1], board.shape[:-1])
    h = hole.expand(*shape, 5).reshape(-1, 5)
    b = board.expand(*shape, 5).reshape(-1, 5)
    out = torch.empty(h.shape[0], dtype=torch.int32, device=h.device)
    for s in range(0, h.shape[0], chunk):
        out[s:s + chunk] = _plo_flat(h[s:s + chunk], b[s:s + chunk])
    return out.reshape(shape)
