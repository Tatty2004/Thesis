"""Cucurucho rules: payoffs for every set of bettors, and deal tables W over the runouts.

n players (seats 0..n-1, seat 0 acts first) ante 1 each; each player bets B = n (the starting pot) or
folds, once, in seat order. S is the bitmask of the final bettors (the no-contest seat counts as one).

Deal table W[b, S, i]: the expected fraction of the pot seat i wins when the bettors are S, over the
turn+river runouts of both boards. Each board is worth half the pot; on each board the best PLO5 hand
among S wins that half and ties split it equally. |S| = 1: that seat gets everything (no showdown).
W[b, 0, :] = 0. Every row S != 0 sums to 1.

Payoff (antes):  u_i(S) = W[S, i] * (n + n|S|) - 1 - n [i in S]   (sums to 0 over i for S != 0).

Runouts are (turn A, river A, turn B, river B): 4 distinct cards from those left in the deck after the
hole cards and both flops. deal_tables samples R of them per deal (fresh for each deal), or, with
runouts=None and R=None, enumerates all C(m,2) * C(m-2,2) of them (m cards left) exactly.
Works on numpy (CPU evaluator) or torch tensors (CUDA tensors use evaluator_torch).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import torch

from . import evaluator


@lru_cache(maxsize=None)
def _member_np(n: int) -> np.ndarray:
    s = np.arange(2 ** n)[:, None]
    return ((s >> np.arange(n)[None, :]) & 1).astype(bool)


def member(n: int, device=None) -> torch.Tensor:
    """bool [2^n, n]: member[S, i] = seat i is in bettor set S."""
    return torch.as_tensor(_member_np(n), device=device)


def popcount(n: int, device=None) -> torch.Tensor:
    return member(n, device).sum(-1)


def payoffs(W, n: int | None = None):
    """u_i(S) for every S: W [..., 2^n, n] -> U [..., 2^n, n] (same type as W). Row S = 0 is unreachable."""
    is_np = isinstance(W, np.ndarray)
    Wt = torch.as_tensor(W)
    n = Wt.shape[-1] if n is None else n
    if Wt.shape[-2] != 2 ** n or Wt.shape[-1] != n:
        raise ValueError(f"W must be [..., 2^n, n], got {tuple(Wt.shape)} for n={n}")
    m = member(n, Wt.device).to(Wt.dtype)
    pot = n + n * m.sum(-1)  # [2^n]
    U = Wt * pot[:, None] - 1.0 - n * m
    return U.numpy() if is_np else U


def remaining_cards(holes: torch.Tensor, flops: torch.Tensor, deck=None) -> torch.Tensor:
    """Cards of `deck` (default all 52) not among the holes and flops: long [B, m], ascending.
    Raises if a deal repeats a card or uses a card outside the deck."""
    B = holes.shape[0]
    dev = holes.device
    used = torch.cat([holes.reshape(B, -1), flops.reshape(B, -1)], 1)
    in_deck = torch.zeros(52, dtype=torch.bool, device=dev)
    in_deck[torch.as_tensor(np.arange(52) if deck is None else np.asarray(deck), device=dev)] = True
    present = torch.zeros(B, 52, dtype=torch.int16, device=dev)
    present.scatter_add_(1, used, torch.ones_like(used, dtype=torch.int16))
    if bool((present > 1).any()):
        raise ValueError("a deal uses the same card twice")
    if bool(((present > 0) & ~in_deck[None]).any()):
        raise ValueError("a deal uses a card outside the deck")
    left = in_deck[None] & (present == 0)
    m = int(left[0].sum())
    # True entries first, in card order (stable sort on the negated mask)
    order = torch.argsort((~left).to(torch.int8), dim=1, stable=True)[:, :m]
    return order


def sample_runouts(holes, flops, R: int, gen: torch.Generator | None = None, deck=None) -> torch.Tensor:
    """R independent runouts per deal, each 4 distinct cards from the cards left: long [B, R, 4]."""
    rem = remaining_cards(holes, flops, deck)  # [B, m]
    B, m = rem.shape
    if m < 4:
        raise ValueError(f"only {m} cards left for the runout")
    keys = torch.rand(B, R, m, generator=gen, device=rem.device)
    pos = keys.topk(4, dim=-1).indices  # 4 distinct positions, uniformly random order
    return torch.gather(rem[:, None, :].expand(B, R, m), 2, pos)


@lru_cache(maxsize=None)
def _runout_index(m: int) -> np.ndarray:
    """All (i, j | k, l) with i < j, k < l, {k, l} disjoint from {i, j}: int64 [C(m,2) C(m-2,2), 4]."""
    out = []
    for i, j in combinations(range(m), 2):
        rest = [x for x in range(m) if x != i and x != j]
        for k, l in combinations(rest, 2):
            out.append((i, j, k, l))
    return np.array(out, dtype=np.int64)


def all_runouts(holes, flops, deck=None) -> torch.Tensor:
    """Every runout of every deal: long [B, K, 4], K = C(m,2) C(m-2,2)."""
    rem = remaining_cards(holes, flops, deck)
    idx = torch.as_tensor(_runout_index(rem.shape[1]), device=rem.device)
    return rem[:, idx]


def _plo_values(hole: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    if hole.is_cuda:
        from .evaluator_torch import plo_value_t
        return plo_value_t(hole, board)
    return torch.from_numpy(evaluator.plo_value(hole.numpy(), board.numpy()))


def _share_sum(v: torch.Tensor, mem: torch.Tensor, out: torch.Tensor) -> None:
    """Add sum over rows of the pot-half shares: v int [B, K, n] values on one board -> out [B, 2^n, n]."""
    B, K, n = v.shape
    vm = torch.where(mem[None, None], v[:, :, None, :], torch.full_like(v[:, :, None, :], -1))  # [B,K,S,n]
    best = vm.amax(-1, keepdim=True)
    win = (vm == best) & mem[None, None]
    cnt = win.sum(-1, keepdim=True).clamp(min=1)
    out += (win.to(out.dtype) / cnt).sum(1)


def deal_tables(holes, flops, runouts=None, R: int | None = None, gen: torch.Generator | None = None,
                deck=None, dtype=torch.float32, chunk_elems: int = 1 << 25):
    """W [B, 2^n, n] for deals holes [B, n, 5], flops [B, 2, 3] (numpy in -> numpy out, torch in -> torch out).

    runouts [B, R, 4] given: use them. Else R given: sample R per deal (gen). Else: enumerate all exactly."""
    is_np = isinstance(holes, np.ndarray)
    holes_t = torch.as_tensor(holes, dtype=torch.int64)
    dev = holes_t.device
    flops_t = torch.as_tensor(flops, dtype=torch.int64, device=dev)
    B, n, _ = holes_t.shape
    if flops_t.shape != (B, 2, 3):
        raise ValueError(f"flops must be [B, 2, 3], got {tuple(flops_t.shape)}")
    if runouts is None:
        if R is not None:
            runouts = sample_runouts(holes_t, flops_t, R, gen, deck)
        else:
            runouts = all_runouts(holes_t, flops_t, deck)
    else:
        runouts = torch.as_tensor(runouts, dtype=torch.int64, device=dev)
        remaining_cards(holes_t, flops_t, deck)  # validates the deal itself
    K = runouts.shape[1]
    mem = member(n, dev)
    out = torch.zeros(B, 2 ** n, n, dtype=dtype, device=dev)
    # chunk over runouts so that B * k * 2^n * n stays bounded
    step = max(1, chunk_elems // max(1, B * (2 ** n) * n))
    for k0 in range(0, K, step):
        ro = runouts[:, k0:k0 + step]  # [B, k, 4]
        k = ro.shape[1]
        for board, cards in ((0, ro[..., 0:2]), (1, ro[..., 2:4])):
            full = torch.cat([flops_t[:, None, board, :].expand(B, k, 3), cards], -1)  # [B, k, 5]
            v = _plo_values(holes_t[:, None, :, :].expand(B, k, n, 5).reshape(-1, 5),
                            full[:, :, None, :].expand(B, k, n, 5).reshape(-1, 5)).reshape(B, k, n)
            _share_sum(v.to(dev), mem, out)
    out *= 0.5 / K
    return out.numpy() if is_np else out
