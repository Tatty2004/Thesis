"""Fast hand values on the CPU: a table over every 5-card set, and PLO5 (exactly 2 hole + 3 board).

Values are int32, higher is better, and two hands tie exactly when their values are equal. They are
dense class numbers 0..7461 (7,462 distinct 5-card hands: 0 = 7-5-4-3-2 offsuit, 7461 = royal
flush). The wheel A-2-3-4-5 is the lowest straight; straights don't wrap (Q-K-A-2-3 is no straight).

    TABLE[colex(sorted c0 < c1 < c2 < c3 < c4)] = class,  colex = C(c0,1) + C(c1,2) + C(c2,3) + C(c3,4) + C(c4,5)

rank5(cards[..., 5]) looks the table up; plo_value(hole[..., 5], board[..., 5]) is the max over the
C(5,2) = 10 hole pairs x C(5,3) = 10 board triples (compiled with numba, parallel over the batch).
category(value) gives 0 high card .. 8 straight flush.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

N5 = 2598960  # C(52, 5)
NUM_CLASSES = 7462

BINOM = np.zeros((53, 6), dtype=np.int64)
for _n in range(53):
    for _k in range(6):
        if _k <= _n:
            _v = 1
            for _i in range(_k):
                _v = _v * (_n - _i) // (_i + 1)
            BINOM[_n, _k] = _v

HOLE_PAIRS = np.array([(i, j) for i in range(5) for j in range(i + 1, 5)], dtype=np.int64)  # 10 x 2
BOARD_TRIPLES = np.array([(i, j, k) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)],
                         dtype=np.int64)  # 10 x 3

# first class number of each category (filled by _build); category(v) = searchsorted
CATEGORY_NAMES = ("high card", "one pair", "two pair", "three of a kind", "straight", "flush",
                  "full house", "four of a kind", "straight flush")


@njit(cache=True)
def _score_sorted(c):
    """Strength score of 5 sorted distinct cards: category * 13^5 + tiebreak ranks in base 13."""
    cnt = np.zeros(13, dtype=np.int64)
    flush = True
    for i in range(5):
        cnt[c[i] // 4] += 1
        if c[i] % 4 != c[0] % 4:
            flush = False
    distinct = 0
    for r in range(13):
        if cnt[r] > 0:
            distinct += 1
    top = -1
    if distinct == 5:
        r0 = c[0] // 4
        r4 = c[4] // 4
        if r4 - r0 == 4:
            top = r4
        elif c[0] // 4 == 0 and c[1] // 4 == 1 and c[2] // 4 == 2 and c[3] // 4 == 3 and r4 == 12:
            top = 3
    # tiebreak ranks: by multiplicity (4..1), then rank (high to low)
    tb = np.zeros(5, dtype=np.int64)
    m = 0
    for mult in range(4, 0, -1):
        for r in range(12, -1, -1):
            if cnt[r] == mult:
                tb[m] = r
                m += 1
    big = 0
    for i in range(5):
        big = big * 13 + tb[i]
    if top >= 0:
        cat = 8 if flush else 4
        return cat * 371293 + top * 28561
    if flush:
        return 5 * 371293 + big
    # pattern of multiplicities
    mx = 0
    pairs = 0
    for r in range(13):
        if cnt[r] > mx:
            mx = cnt[r]
        if cnt[r] == 2:
            pairs += 1
    if mx == 4:
        cat = 7
    elif mx == 3 and pairs == 1:
        cat = 6
    elif mx == 3:
        cat = 3
    elif pairs == 2:
        cat = 2
    elif pairs == 1:
        cat = 1
    else:
        cat = 0
    return cat * 371293 + big


@njit(cache=True)
def _all_scores(binom):
    out = np.empty(2598960, dtype=np.int64)
    c = np.empty(5, dtype=np.int64)
    for c4 in range(4, 52):
        for c3 in range(3, c4):
            for c2 in range(2, c3):
                for c1 in range(1, c2):
                    for c0 in range(0, c1):
                        c[0] = c0
                        c[1] = c1
                        c[2] = c2
                        c[3] = c3
                        c[4] = c4
                        idx = binom[c0, 1] + binom[c1, 2] + binom[c2, 3] + binom[c3, 4] + binom[c4, 5]
                        out[idx] = _score_sorted(c)
    return out


_TABLE = None
_CATEGORY_START = None


def table() -> np.ndarray:
    """int32 [2598960]: class (0..7461) of each 5-card set by colex index. Built once per process (~1 s)."""
    global _TABLE, _CATEGORY_START
    if _TABLE is None:
        scores = _all_scores(BINOM)
        uniq, inv = np.unique(scores, return_inverse=True)
        if len(uniq) != NUM_CLASSES:
            raise RuntimeError(f"expected {NUM_CLASSES} classes, got {len(uniq)}")
        _TABLE = inv.astype(np.int32)
        _CATEGORY_START = np.searchsorted(uniq // 371293, np.arange(9)).astype(np.int32)
    return _TABLE


def category(value):
    """Category (0 high card .. 8 straight flush) of class values."""
    table()
    return np.searchsorted(_CATEGORY_START, np.asarray(value), side="right") - 1


def colex5(cards):
    """Colex index of 5 cards (any order), [..., 5] -> int64 [...]."""
    s = np.sort(np.asarray(cards, dtype=np.int64), axis=-1)
    return (BINOM[s[..., 0], 1] + BINOM[s[..., 1], 2] + BINOM[s[..., 2], 3]
            + BINOM[s[..., 3], 4] + BINOM[s[..., 4], 5])


def rank5(cards) -> np.ndarray:
    """Class value of 5-card hands: int array [..., 5] -> int32 [...]."""
    return table()[colex5(cards)]


@njit(cache=True, inline="always")
def _idx5(a, b, x, y, z, binom):
    # sort 5 values (a, b, x, y, z) and return their colex index
    v0, v1, v2, v3, v4 = a, b, x, y, z
    # sorting network for 5 elements (9 compare-exchanges)
    if v0 > v1:
        v0, v1 = v1, v0
    if v3 > v4:
        v3, v4 = v4, v3
    if v2 > v4:
        v2, v4 = v4, v2
    if v2 > v3:
        v2, v3 = v3, v2
    if v0 > v3:
        v0, v3 = v3, v0
    if v0 > v2:
        v0, v2 = v2, v0
    if v1 > v4:
        v1, v4 = v4, v1
    if v1 > v3:
        v1, v3 = v3, v1
    if v1 > v2:
        v1, v2 = v2, v1
    return binom[v0, 1] + binom[v1, 2] + binom[v2, 3] + binom[v3, 4] + binom[v4, 5]


@njit(cache=True, parallel=True)
def _plo_batch(hole, board, tab, binom, hp, bt):
    n = hole.shape[0]
    out = np.empty(n, dtype=np.int32)
    for i in prange(n):
        best = -1
        for p in range(10):
            a = hole[i, hp[p, 0]]
            b = hole[i, hp[p, 1]]
            for q in range(10):
                v = tab[_idx5(a, b, board[i, bt[q, 0]], board[i, bt[q, 1]], board[i, bt[q, 2]], binom)]
                if v > best:
                    best = v
        out[i] = best
    return out


def plo_value(hole, board) -> np.ndarray:
    """PLO5 value: exactly 2 of the 5 hole cards and exactly 3 of the 5 board cards.

    hole, board: int arrays [..., 5] with broadcastable batch shapes -> int32 [...]."""
    hole = np.asarray(hole, dtype=np.int64)
    board = np.asarray(board, dtype=np.int64)
    if hole.shape[-1] != 5 or board.shape[-1] != 5:
        raise ValueError("hole and board need 5 cards each (last axis)")
    shape = np.broadcast_shapes(hole.shape[:-1], board.shape[:-1])
    h = np.ascontiguousarray(np.broadcast_to(hole, shape + (5,)).reshape(-1, 5))
    b = np.ascontiguousarray(np.broadcast_to(board, shape + (5,)).reshape(-1, 5))
    return _plo_batch(h, b, table(), BINOM, HOLE_PAIRS, BOARD_TRIPLES).reshape(shape)
