"""Slow, plain-Python hand ranking, written separately from evaluator.py to check it.

ref_rank5(cards) returns a tuple that compares like poker hands (bigger is better):
    (category, tiebreak ranks...)
category: 0 high card, 1 one pair, 2 two pair, 3 three of a kind, 4 straight, 5 flush,
          6 full house, 7 four of a kind, 8 straight flush.
ref_plo(hole5, board5) is the best hand using exactly 2 hole cards and exactly 3 board cards.
"""
from __future__ import annotations

from itertools import combinations


def _straight_top(rank_set):
    """Highest straight in a set of 5 distinct ranks (0..12), or None. A-2-3-4-5 is 5-high (3)."""
    rs = sorted(rank_set)
    if len(rs) != 5:
        return None
    if rs == [0, 1, 2, 3, 12]:
        return 3
    if rs[4] - rs[0] == 4:
        return rs[4]
    return None


def ref_rank5(cards) -> tuple:
    cards = [int(c) for c in cards]
    if len(cards) != 5 or len(set(cards)) != 5:
        raise ValueError(f"need 5 distinct cards, got {cards}")
    ranks = [c // 4 for c in cards]
    suits = [c % 4 for c in cards]
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    # ranks ordered by (multiplicity, rank), both descending
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [m for _, m in groups]
    order = [r for r, _ in groups]
    flush = len(set(suits)) == 1
    top = _straight_top(set(ranks)) if len(counts) == 5 else None
    if flush and top is not None:
        return (8, top)
    if shape == [4, 1]:
        return (7, *order)
    if shape == [3, 2]:
        return (6, *order)
    if flush:
        return (5, *sorted(ranks, reverse=True))
    if top is not None:
        return (4, top)
    if shape == [3, 1, 1]:
        return (3, *order)
    if shape == [2, 2, 1]:
        return (2, *order)
    if shape == [2, 1, 1, 1]:
        return (1, *order)
    return (0, *sorted(ranks, reverse=True))


def ref_plo(hole, board) -> tuple:
    hole = [int(c) for c in hole]
    board = [int(c) for c in board]
    if len(hole) != 5 or len(board) != 5:
        raise ValueError("PLO5 needs 5 hole and 5 board cards")
    best = None
    for hp in combinations(hole, 2):
        for bt in combinations(board, 3):
            v = ref_rank5(hp + bt)
            if best is None or v > best:
                best = v
    return best


def ref_best_any5(cards) -> tuple:
    """Best 5 of any cards (hold'em style). Only for tests that show PLO differs from it."""
    return max(ref_rank5(c) for c in combinations([int(x) for x in cards], 5))
