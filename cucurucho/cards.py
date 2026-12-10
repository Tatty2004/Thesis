"""Cards as integers: card = 4 * rank + suit, rank 0..12 = 2..A, suit 0..3 = c, d, h, s.

    parse_cards("AhKh7c7d2s") -> array([50, 46, 20, 21, 0])
    format_cards([50, 46]) -> "AhKh"
    parse_flops("QhJh4c/9s8s2d") -> array([[42, 38, 8], [31, 27, 1]])
    small_deck("89TJQKA", "cdh") -> the 21 cards of those ranks and suits, sorted
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
FULL_DECK = np.arange(52, dtype=np.int64)


def card(rank: int, suit: int) -> int:
    return 4 * rank + suit


def rank_of(c):
    return c // 4


def suit_of(c):
    return c % 4


def parse_card(s: str) -> int:
    if len(s) != 2 or s[0] not in RANKS or s[1] not in SUITS:
        raise ValueError(f"bad card {s!r}")
    return 4 * RANKS.index(s[0]) + SUITS.index(s[1])


def parse_cards(s: str) -> np.ndarray:
    """Parse concatenated cards ("AhKh7c"); spaces, commas and slashes are ignored."""
    t = "".join(ch for ch in s if ch not in " ,/|-")
    if len(t) % 2:
        raise ValueError(f"odd length card string {s!r}")
    out = np.array([parse_card(t[i:i + 2]) for i in range(0, len(t), 2)], dtype=np.int64)
    if len(set(out.tolist())) != len(out):
        raise ValueError(f"duplicate card in {s!r}")
    return out


def parse_flops(s: str) -> np.ndarray:
    """"QhJh4c/9s8s2d" -> int64 [2, 3] (flop A, flop B)."""
    parts = [p for p in s.replace("|", "/").split("/") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"need two flops separated by '/': {s!r}")
    out = np.stack([parse_cards(p) for p in parts])
    if out.shape != (2, 3):
        raise ValueError(f"each flop needs 3 cards: {s!r}")
    if len(set(out.ravel().tolist())) != 6:
        raise ValueError(f"duplicate card across flops: {s!r}")
    return out


def format_card(c: int) -> str:
    c = int(c)
    if not 0 <= c < 52:
        raise ValueError(f"bad card id {c}")
    return RANKS[c // 4] + SUITS[c % 4]


def format_cards(a: Iterable[int]) -> str:
    return "".join(format_card(c) for c in np.asarray(a).ravel())


def format_flops(f) -> str:
    f = np.asarray(f).reshape(2, 3)
    return format_cards(f[0]) + "/" + format_cards(f[1])


def small_deck(ranks, suits) -> np.ndarray:
    """Cards of the given ranks and suits (each a string like "89TJQKA" / "cdh" or ints), sorted.

    The cards keep their standard ids, so every evaluator works unchanged on a small deck."""
    rs = [RANKS.index(r) if isinstance(r, str) else int(r) for r in ranks]
    ss = [SUITS.index(x) if isinstance(x, str) else int(x) for x in suits]
    return np.array(sorted(4 * r + s for r in rs for s in ss), dtype=np.int64)
