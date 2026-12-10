"""Equity features of a Cucurucho hand: how it fares on each board against random hands.

    equity_features(holes [B,5], flops [B,2,3], n, gen=None, samples=512, deck=None, salt=0) -> F [B, 4 (n-1)]

Columns (FEATURE_NAMES(n) lists them), for j = 1 .. n-1 in that order, 4 per j:

    eqA_j    expected share of board A's half of the pot against j random opponent hands: 1 when the
             hand wins board A alone, 1/t in a t-way tie, 0 when it loses; averaged over random turn and
             river cards on both boards
    eqB_j    the same on board B
    share_j  (eqA_j + eqB_j) / 2: the expected fraction of the pot when the hand and those j opponents all
             bet. share_{n-1} is the pot share when everyone at the table bets.
    scoop_j  probability of winning both boards alone (no tie on either) against those j opponents

Each sample draws n-1 opponent hands and one runout (turn and river on A, turn and river on B) without
replacement from the cards that are in `deck` (default: all 52) and not in the hand or the flops. The
vs-j columns use the first j of those opponents, so every column comes from the same samples and each
is unbiased for its j. Hands are valued with core's PLO evaluator (exactly 2 hole + 3 board cards).

Randomness. gen=None (the default) is deterministic: a counter-based integer hash of (salt, the
hand's sorted cards, each sorted flop, sample index, card slot) picks the cards, so the same infoset
always gets the same features, on any device. BucketPolicy relies on this: the bucket of an infoset is
a fixed function of it. With a torch.Generator the cards are drawn with torch.rand instead.

Monte Carlo noise: the standard error of eqA_j / eqB_j is at most 0.5 / sqrt(samples) (about 0.022 at
512 samples), of share_j smaller (the two boards average), of scoop_j sqrt(p (1-p) / samples).
`python -m cucurucho.features --bench` measures cost and noise (NOTES-buckets.md has the numbers).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

_M32 = 0xFFFFFFFF
PER_J = ("eqA", "eqB", "share", "scoop")


def FEATURE_NAMES(n: int) -> list[str]:
    """Column names of equity_features for a table of n players."""
    return [f"{name}_{j}" for j in range(1, n) for name in PER_J]


def feature_index(n: int, name: str, j: int) -> int:
    """Column of feature `name` (eqA, eqB, share, scoop) against j opponents, for n players."""
    if not 1 <= j <= n - 1:
        raise ValueError(f"j must be in 1..{n - 1}")
    return 4 * (j - 1) + PER_J.index(name)


# ---------------------------------------------------------------------------------------------
# Counter-based hash (lowbias32, Wellons), on int64 tensors holding uint32 values. Products of two
# values below 2^32 can pass 2^63 and wrap, but the low 32 bits stay exact, and those are all we keep.

def _lowbias32(x: torch.Tensor) -> torch.Tensor:
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def _row_keys(holes: torch.Tensor, flops: torch.Tensor, salt: int) -> torch.Tensor:
    """One 32-bit key per row from the sorted hole cards and each sorted flop (order-free)."""
    cards = torch.cat([holes.sort(-1).values, flops[:, 0].sort(-1).values, flops[:, 1].sort(-1).values], -1)
    k = torch.full((cards.shape[0],), salt & _M32, dtype=torch.long, device=cards.device)
    for j in range(cards.shape[1]):
        k = _lowbias32(k ^ (((cards[:, j] + 1) * 0x9E3779B1) & _M32))
    return k


def _sample_keys(rowkey: torch.Tensor, s0: int, S: int, N: int) -> torch.Tensor:
    """[Bc, S, N] distinct int64 keys per (row, sample): hash bits above 6, the slot below."""
    dev = rowkey.device
    s = torch.arange(s0, s0 + S, device=dev, dtype=torch.long)
    slot = torch.arange(N, device=dev, dtype=torch.long)
    ks = _lowbias32(rowkey[:, None] ^ ((s * 0x85EBCA6B) & _M32)[None, :])
    u = _lowbias32(ks[:, :, None] ^ ((slot * 0xC2B2AE35) & _M32)[None, None, :])
    return ((u >> 6) << 6) | slot


# ---------------------------------------------------------------------------------------------
# Evaluator dispatch: core's PLO evaluator (torch on GPU, numba on CPU), or one passed in (tests).

def default_evaluator(hole: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
    """PLO values (higher is better) of [N,5] hole cards on [N,5] boards, on the inputs' device."""
    if hole.device.type == "cpu":
        from cucurucho.evaluator import plo_value
        return torch.from_numpy(np.asarray(plo_value(hole.numpy(), board.numpy())).astype(np.int64))
    from cucurucho.evaluator_torch import plo_value_t
    return plo_value_t(hole, board).long()


def _evaluate(evaluator, hole: torch.Tensor, board: torch.Tensor, chunk: int) -> torch.Tensor:
    out = torch.empty(hole.shape[0], dtype=torch.long, device=hole.device)
    for a in range(0, hole.shape[0], chunk):
        out[a:a + chunk] = evaluator(hole[a:a + chunk].contiguous(), board[a:a + chunk].contiguous())
    return out


def _shares(v: torch.Tensor):
    """v [Bc, S, 1+m] hand values (hero first). Per j = 1..m: hero's share of this board against the
    first j opponents, and whether hero wins it alone. Returns ([Bc,S,m] float, [Bc,S,m] bool)."""
    hero, opp = v[..., :1], v[..., 1:]
    best = opp.cummax(-1).values
    ties = (opp == hero).cumsum(-1)
    alone = hero > best
    share = alone.float() + (hero == best).float() / (1 + ties).float()
    return share, alone


def equity_features(holes, flops, n: int, gen: torch.Generator | None = None, samples: int = 512,
                    deck=None, salt: int = 0, evaluator=None, rows_per_chunk: int | None = None,
                    eval_chunk: int = 1 << 18) -> torch.Tensor:
    """Monte Carlo equity features (module docstring) of each hand, on the device of `holes`."""
    holes = torch.as_tensor(holes, dtype=torch.long)
    flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
    dev, B, m = holes.device, holes.shape[0], n - 1
    if not 2 <= n <= 6:
        raise ValueError("n must be 2..6")
    evaluator = evaluator or default_evaluator
    k = 5 * m + 4
    in_deck = torch.zeros(52, dtype=torch.bool, device=dev)
    if deck is None:
        in_deck[:] = True
    else:
        in_deck[torch.as_tensor(deck, dtype=torch.long, device=dev)] = True
    used = torch.zeros(B, 52, dtype=torch.bool, device=dev)
    used.scatter_(1, holes, True)
    used.scatter_(1, flops.reshape(B, 6), True)
    avail = in_deck[None, :] & ~used
    counts = avail.sum(1)
    if B == 0:
        return torch.zeros(0, 4 * m, device=dev)
    N = int(counts[0])
    if not bool((counts == N).all()) or int(used.sum(1).min()) != 11:
        raise ValueError("every hand and flop card must be distinct and in the deck")
    if N < k:
        raise ValueError(f"{N} cards left, need {k} for {m} opponents and a runout")
    rem = torch.where(avail, torch.arange(52, device=dev), 52).sort(1).values[:, :N]
    rowkey = _row_keys(holes, flops, salt) if gen is None else None
    S = samples
    if rows_per_chunk is None:
        rows_per_chunk = max(1, min(B, (1 << 23) // max(1, S * max(N, (1 + m) * 2 * 5))))
    out = torch.empty(B, 4 * m, dtype=torch.float32, device=dev)
    for a in range(0, B, rows_per_chunk):
        b = min(B, a + rows_per_chunk)
        Bc = b - a
        if gen is None:
            keys = _sample_keys(rowkey[a:b], 0, S, N)
        else:
            keys = torch.rand(Bc, S, N, generator=gen, device=dev)
        idx = torch.topk(keys, k, dim=-1, largest=False, sorted=True).indices
        drawn = torch.gather(rem[a:b, None, :].expand(Bc, S, N), 2, idx)
        opp = drawn[..., :5 * m].reshape(Bc, S, m, 5)
        run = drawn[..., 5 * m:]
        fl = flops[a:b]
        boardA = torch.cat([fl[:, None, 0, :].expand(Bc, S, 3), run[..., 0:2]], -1)
        boardB = torch.cat([fl[:, None, 1, :].expand(Bc, S, 3), run[..., 2:4]], -1)
        hands = torch.cat([holes[a:b, None, None, :].expand(Bc, S, 1, 5), opp], 2).reshape(-1, 5)
        vA = _evaluate(evaluator, hands, boardA[:, :, None, :].expand(Bc, S, 1 + m, 5).reshape(-1, 5),
                       eval_chunk).reshape(Bc, S, 1 + m)
        vB = _evaluate(evaluator, hands, boardB[:, :, None, :].expand(Bc, S, 1 + m, 5).reshape(-1, 5),
                       eval_chunk).reshape(Bc, S, 1 + m)
        shA, winA = _shares(vA)
        shB, winB = _shares(vB)
        eqA, eqB = shA.mean(1), shB.mean(1)
        scoop = (winA & winB).float().mean(1)
        out[a:b] = torch.stack([eqA, eqB, (eqA + eqB) / 2, scoop], -1).reshape(Bc, 4 * m)
    return out


# ---------------------------------------------------------------------------------------------

def _bench(argv=None) -> None:
    ap = argparse.ArgumentParser(description="cost and Monte Carlo noise of equity_features")
    ap.add_argument("--n", type=int, nargs="+", default=[2, 6])
    ap.add_argument("--samples", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--hands", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    g = torch.Generator(device="cpu").manual_seed(0)
    perm = torch.argsort(torch.rand(a.hands, 52, generator=g), 1)[:, :11]
    holes, flops = perm[:, :5].to(dev), perm[:, 5:].reshape(-1, 2, 3).to(dev)
    print(f"device {dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}), {a.hands} hands")
    for n in a.n:
        names = FEATURE_NAMES(n)
        for S in a.samples:
            equity_features(holes[:64], flops[:64], n, samples=S)  # warm-up / compile
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            F1 = equity_features(holes, flops, n, samples=S, salt=1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            F2 = equity_features(holes, flops, n, samples=S, salt=2)
            se = ((F1 - F2).float().std(0) / np.sqrt(2)).cpu().numpy()
            evals = a.hands * S * n * 2
            print(f"n {n} samples {S}: {a.hands / dt:,.0f} hands/s, {evals / dt:,.0f} PLO evals/s; "
                  "std error " + ", ".join(f"{nm} {e:.4f}" for nm, e in zip(names, se)
                                           if nm.endswith(("_1", f"_{n - 1}"))))


if __name__ == "__main__":
    _bench()
