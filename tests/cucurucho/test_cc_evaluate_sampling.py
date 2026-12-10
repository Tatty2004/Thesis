"""Eval stream: card sampling and the FlopMadeHand baseline's 5-card categories (vs pokerkit)."""
from __future__ import annotations

import random

import pytest
import torch

from cucurucho.evaluate.baselines import CATEGORY_NAMES, FlopMadeHand, category5, flop_category
from cucurucho.evaluate.sampling import enumerate_others, sample_heroes, sample_others, sample_without_replacement

RANKS, SUITS = "23456789TJQKA", "cdhs"


def fmt(c):
    return RANKS[c // 4] + SUITS[c % 4]


def test_sample_others_disjoint_and_placed():
    g = torch.Generator().manual_seed(0)
    flops = sample_without_replacement(torch.ones(50, 52, dtype=torch.bool), 6, 1, g)[:, 0].view(50, 2, 3)
    hero = sample_heroes(flops, g)
    for n in range(2, 7):
        for seat in range(n):
            holes = sample_others(hero, flops, n, seat, 9, g)
            assert holes.shape == (50, 9, n, 5)
            assert (holes[:, :, seat] == hero[:, None]).all()
            allc = torch.cat([holes.reshape(50, 9, -1), flops.reshape(50, 1, 6).expand(50, 9, 6)], -1)
            s = allc.sort(-1).values
            assert (s[..., 1:] != s[..., :-1]).all()  # no card twice in a deal


def test_sample_others_small_deck_and_uniform():
    deck = [4 * r + s for r in range(6, 13) for s in range(3)]  # 21 cards
    g = torch.Generator().manual_seed(1)
    flops = torch.tensor([[[48, 45, 42], [36, 33, 30]]])  # AcKdQh / JcTd9h
    hero = sample_heroes(flops.expand(2000, 2, 3).contiguous(), g, deck=deck)
    assert set(hero.unique().tolist()) <= set(deck) - set(flops.flatten().tolist())
    holes = sample_others(hero[:1], flops, 2, 0, 20000, g, deck=deck)
    opp = holes[0, :, 1].flatten()
    counts = torch.bincount(opp, minlength=52)[[c for c in deck if c not in flops.flatten().tolist() and c not in hero[0].tolist()]]
    assert counts.min() > 0.8 * counts.float().mean() and counts.max() < 1.2 * counts.float().mean()
    en = enumerate_others(hero[:3], flops.expand(3, 2, 3), 2, 1, deck)
    assert en.shape == (3, 252, 2, 5)


def test_category5_matches_pokerkit():
    pk = pytest.importorskip("pokerkit")
    rng = random.Random(0)
    names = {"High card": 0, "One pair": 1, "Two pair": 2, "Three of a kind": 3, "Straight": 4, "Flush": 5,
             "Full house": 6, "Four of a kind": 7, "Straight flush": 8}
    hands = [rng.sample(range(52), 5) for _ in range(3000)]
    # make sure the rare categories appear
    hands += [[48, 44, 40, 36, 32], [0, 4, 8, 12, 48], [1, 5, 9, 13, 49], [0, 1, 2, 3, 4], [0, 1, 2, 4, 5],
              [0, 4, 8, 12, 20], [0, 1, 4, 5, 8], [0, 1, 2, 4, 8], [0, 4, 8, 12, 17]]
    got = category5(torch.tensor(hands)).tolist()
    for hnd, c in zip(hands, got):
        label = str(pk.StandardHighHand("".join(fmt(x) for x in hnd))).split(" (")[0]
        assert names[label] == c, (hnd, label, CATEGORY_NAMES[c])


def test_flop_category_uses_exactly_two_hole_cards():
    to = {RANKS[r] + SUITS[s]: 4 * r + s for r in range(13) for s in range(4)}
    hole = torch.tensor([[to[c] for c in ("Ah", "Kh", "Qh", "Jh", "2c")]])
    # four hearts in hand + one on the flop is no flush; Q J (hole) + T 9 8 (flop) is a straight
    flop = torch.tensor([[to[c] for c in ("Th", "9c", "8d")]])
    assert flop_category(hole, flop).item() == 4
    # three hearts on the flop: A K (hole) + T 9 3 hearts is a flush; no straight flush (J would be a 3rd hole card)
    flop2 = torch.tensor([[to[c] for c in ("Th", "9h", "3h")]])
    assert flop_category(hole, flop2).item() == 5
    # trips on the flop do not play alone: the hand still uses two hole cards (2c + an ace/king -> trips)
    flop3 = torch.tensor([[to[c] for c in ("2d", "2h", "2s")]])
    assert flop_category(hole, flop3).item() == 7  # 2c in hand + three 2s on the flop = quads (2c + any)
    pol = FlopMadeHand(2)
    assert pol.prob_bet(hole.repeat(2, 1), torch.stack([torch.cat([flop, flop2]), torch.cat([flop2, flop])], 1), 2, 0, 0).tolist() == [1.0, 1.0]
