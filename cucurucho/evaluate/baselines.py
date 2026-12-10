"""Baseline policies and the policy-spec resolver used by the eval CLIs.

AlwaysBet, Random (bet 50%), FlopMadeHand (bet iff the best made hand on either flop, from exactly 2 hole
cards + the 3 flop cards, is at least a given category; two pair by default). FlopMadeHand needs no
equity and no core evaluator: its 5-card category is computed here, which also makes it an outside
sanity check of core's category boundaries. buckets' ThresholdPolicy joins via `resolve_policy` once merged.

resolve_policy("builtin:always_bet" | "builtin:random" | "builtin:flop_made" | "builtin:flop_made3" |
"builtin:threshold" | <policy dir>) -> Policy.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import torch

PAIRS = torch.tensor(list(combinations(range(5), 2)), dtype=torch.long)  # [10, 2]
CATEGORY_NAMES = ["high card", "pair", "two pair", "trips", "straight", "flush", "full house", "quads",
                  "straight flush"]


class ConstantPolicy:
    def __init__(self, p: float, name: str):
        self.p, self.name = float(p), name

    def prob_bet(self, holes, flops, n, seat, h):
        holes = torch.as_tensor(holes)
        return torch.full((holes.shape[0],), self.p, dtype=torch.float32, device=holes.device)


def category5(cards: torch.Tensor) -> torch.Tensor:
    """cards [..., 5] (0..51) -> category 0..8 (high card .. straight flush)."""
    r, s = cards // 4, cards % 4
    flush = (s == s[..., :1]).all(-1)
    counts = torch.zeros(*cards.shape[:-1], 13, dtype=torch.long, device=cards.device)
    counts.scatter_add_(-1, r, torch.ones_like(r))
    cs = counts.sort(-1, descending=True).values
    c0, c1 = cs[..., 0], cs[..., 1]
    distinct = (counts > 0).sum(-1) == 5
    rs = r.sort(-1).values
    wheel = (rs == torch.tensor([0, 1, 2, 3, 12], device=cards.device)).all(-1)
    straight = distinct & (((rs[..., 4] - rs[..., 0]) == 4) | wheel)
    cat = torch.zeros_like(c0)
    cat = torch.where(c0 == 2, torch.ones_like(cat), cat)
    cat = torch.where((c0 == 2) & (c1 == 2), torch.full_like(cat, 2), cat)
    cat = torch.where(c0 == 3, torch.full_like(cat, 3), cat)
    cat = torch.where(straight, torch.full_like(cat, 4), cat)
    cat = torch.where(flush, torch.full_like(cat, 5), cat)
    cat = torch.where((c0 == 3) & (c1 == 2), torch.full_like(cat, 6), cat)
    cat = torch.where(c0 == 4, torch.full_like(cat, 7), cat)
    cat = torch.where(straight & flush, torch.full_like(cat, 8), cat)
    return cat


def flop_category(hole: torch.Tensor, flop: torch.Tensor) -> torch.Tensor:
    """Best made-hand category from exactly 2 of the 5 hole cards + the 3 flop cards. hole [B,5], flop [B,3]."""
    pairs = hole[:, PAIRS.to(hole.device)]  # [B, 10, 2]
    five = torch.cat([pairs, flop[:, None, :].expand(-1, PAIRS.shape[0], 3)], dim=-1)
    return category5(five).max(-1).values


class FlopMadeHand:
    """Bet iff the best made hand on flop A or flop B is at least `min_cat` (2 = two pair)."""

    def __init__(self, min_cat: int = 2):
        self.min_cat = int(min_cat)
        self.name = f"flop_made_ge{self.min_cat}"

    def prob_bet(self, holes, flops, n, seat, h):
        holes = torch.as_tensor(holes, dtype=torch.long)
        flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
        ca = flop_category(holes, flops[:, 0])
        cb = flop_category(holes, flops[:, 1])
        return (torch.maximum(ca, cb) >= self.min_cat).to(torch.float32)


BUILTINS = {
    "always_bet": lambda: ConstantPolicy(1.0, "always_bet"),
    "random": lambda: ConstantPolicy(0.5, "random"),
    "flop_made": lambda: FlopMadeHand(2),
    "flop_made3": lambda: FlopMadeHand(3),
}


def resolve_policy(spec: str):
    """'builtin:<name>' or a saved policy directory (core policy.load_policy)."""
    if spec.startswith("builtin:"):
        name = spec.split(":", 1)[1]
        if name in BUILTINS:
            return BUILTINS[name]()
        if name == "threshold":
            from cucurucho.tabular import ThresholdPolicy  # buckets stream
            return ThresholdPolicy()
        raise KeyError(f"unknown builtin policy {name!r}; known: {sorted(BUILTINS)} + threshold")
    from cucurucho.policy import load_policy
    return load_policy(spec)


def policy_name(spec: str, policy=None) -> str:
    """Builtins: the policy's name. Saved policies: the run directory's name (runs/<name>/policy -> <name>),
    since several runs may export policies with the same internal name."""
    if spec.startswith("builtin:"):
        return getattr(policy, "name", None) or spec.split(":", 1)[1]
    p = Path(spec.rstrip("/"))
    return p.parent.name if p.name in ("policy", "export", "final") else p.name
