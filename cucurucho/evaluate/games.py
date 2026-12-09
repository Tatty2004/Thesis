"""What the estimators need from a game: hero samples, the other seats' hands given the hero's cards, and
deal tables W. FullGame = the real 52-card game on one side of the held-out split; SmallDeckGame = the
21-card heads-up gate game (SmallDeckHU of the exact stream), where heroes and opponents can be
enumerated and runouts are exact, so the estimators can be checked against exact exploitability.
"""
from __future__ import annotations

import torch

from .sampling import all_hands, enumerate_others, sample_flops, sample_heroes, sample_others


def default_device(device=None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FullGame:
    """Full deck. Hero flop pairs from `split` ('heldout' by default: boards no model trained on)."""

    def __init__(self, n: int, split: str = "heldout", R: int = 16, device=None, salt: str = "cucurucho-0",
                 frac: float = 0.05):
        self.n, self.split, self.R, self.salt, self.frac = n, split, R, salt, frac
        self.device = default_device(device)
        self.deck = None
        self.name = f"full_n{n}_{split}"

    def heroes(self, N: int, gen: torch.Generator):
        flops = sample_flops(N, gen, self.device, split=self.split, salt=self.salt, frac=self.frac)
        return sample_heroes(flops, gen), flops

    def others(self, hero, flops, seat: int, M, gen):
        return sample_others(hero, flops, self.n, seat, int(M), gen), None

    def tables(self, holes, flops, gen):
        from cucurucho.rules import deal_tables
        return deal_tables(holes, flops, None, R=self.R, gen=gen)

    def describe(self) -> dict:
        return {"game": "full", "n": self.n, "split": self.split, "R": self.R, "salt": self.salt, "frac": self.frac}


class SmallDeckGame:
    """The heads-up 21-card gate game: ranks 8..A, suits c,d,h, one fixed flop pair, exact runouts
    (R=None) or R sampled runouts. heroes('all') enumerates all 3,003 hands; others(M='all') all 252."""

    def __init__(self, flops: str = "AcKdQh/JcTd9h", ranks=range(6, 13), suits=range(3), R=None, device=None, n=2):
        from cucurucho.cards import parse_flops, small_deck
        self.n, self.R = n, R
        self.device = default_device(device)
        self.deck = [int(c) for c in small_deck(list(ranks), list(suits))]
        self.flops_str = flops
        self.flops = torch.as_tensor(parse_flops(flops), dtype=torch.long, device=self.device).view(2, 3)
        self.name = f"smalldeck_n{n}"

    def heroes(self, N, gen: torch.Generator):
        if N == "all":
            hero = all_hands(self.flops.cpu(), self.deck).to(self.device)
        else:
            f = self.flops[None].expand(int(N), 2, 3)
            hero = sample_heroes(f.contiguous(), gen, deck=self.deck)
        return hero, self.flops[None].expand(hero.shape[0], 2, 3).contiguous()

    def others(self, hero, flops, seat: int, M, gen):
        if M == "all":
            holes = enumerate_others(hero.cpu(), flops.cpu(), self.n, seat, self.deck).to(self.device)
            K = holes.shape[1]
            return holes, torch.full((hero.shape[0], K), 1.0 / K, dtype=torch.float64, device=self.device)
        return sample_others(hero, flops, self.n, seat, int(M), gen, deck=self.deck), None

    def tables(self, holes, flops, gen):
        from cucurucho.rules import deal_tables
        return deal_tables(holes, flops, None, R=self.R, gen=None if self.R is None else gen, deck=self.deck)

    def describe(self) -> dict:
        return {"game": "smalldeck", "n": self.n, "flops": self.flops_str, "deck_size": len(self.deck), "R": self.R}
