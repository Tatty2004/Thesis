"""Card sampling for evaluation: heroes (hand + flop pair, optionally restricted to the held-out split)
and the other seats' hands given the hero's cards, for the full deck or any sub-deck.

Local helpers (core's `deals.sample_opponents` has no `deck=` argument, and the small exact game needs
one). Every sampled hand is sorted ascending, so table policies see one canonical order.
"""
from __future__ import annotations

from itertools import combinations

import torch

NCARDS = 52


def deck_mask(deck, device) -> torch.Tensor:
    """bool [52]: True for cards in `deck` (None = full deck)."""
    m = torch.zeros(NCARDS, dtype=torch.bool, device=device)
    if deck is None:
        m[:] = True
    else:
        m[torch.as_tensor(deck, dtype=torch.long, device=device)] = True
    return m


def sample_without_replacement(avail: torch.Tensor, k: int, M: int, gen: torch.Generator) -> torch.Tensor:
    """avail bool [N, 52] -> cards [N, M, k]: M independent uniform k-subsets of each row's available cards
    (random keys, k smallest; unavailable cards get key 2)."""
    N = avail.shape[0]
    keys = torch.rand((N, M, NCARDS), generator=gen, device=avail.device)
    keys = torch.where(avail[:, None, :], keys, torch.full_like(keys, 2.0))
    if int(avail.sum(1).min()) < k:
        raise ValueError(f"only {int(avail.sum(1).min())} cards left, need {k}")
    return keys.topk(k, dim=-1, largest=False).indices


def sample_flops(N: int, gen: torch.Generator, device, deck=None, split: str = "any",
                 salt: str = "cucurucho-0", frac: float = 0.05, max_rounds: int = 200) -> torch.Tensor:
    """flops [N, 2, 3] uniform over ordered disjoint flop pairs from `deck`, restricted to the held-out
    (split='heldout') or training (split='train') side of core's `deals.is_heldout`."""
    avail = deck_mask(deck, device)[None].expand(1, NCARDS)
    out, have = [], 0
    for _ in range(max_rounds):
        want = N - have
        draw = max(64, int(want / (frac if split == "heldout" else (1 - frac if split == "train" else 1.0)) * 1.3) + 64)
        f = sample_without_replacement(avail.expand(draw, NCARDS), 6, 1, gen)[:, 0]  # [draw, 6]
        f = f.view(draw, 2, 3).sort(dim=-1).values
        if split != "any":
            from cucurucho.deals import is_heldout
            ho = torch.as_tensor(is_heldout(f.cpu().numpy(), salt=salt, frac=frac), dtype=torch.bool, device=device).view(-1)
            f = f[ho] if split == "heldout" else f[~ho]
        out.append(f[:want])
        have += out[-1].shape[0]
        if have >= N:
            return torch.cat(out)[:N]
    raise RuntimeError(f"could not draw {N} flop pairs on split {split}")


def sample_heroes(flops: torch.Tensor, gen: torch.Generator, deck=None) -> torch.Tensor:
    """hero holes [N, 5] uniform from `deck` minus each row's flops."""
    N = flops.shape[0]
    avail = deck_mask(deck, flops.device)[None].repeat(N, 1)
    avail.scatter_(1, flops.reshape(N, 6), False)
    return sample_without_replacement(avail, 5, 1, gen)[:, 0].sort(dim=-1).values


def sample_others(hero: torch.Tensor, flops: torch.Tensor, n: int, seat: int, M: int, gen: torch.Generator,
                  deck=None) -> torch.Tensor:
    """holes [N, M, n, 5]: the hero's hand in `seat`, the other n-1 seats' hands uniform without
    replacement from the cards not in the hero's hand or the flops (independently for each of M)."""
    N = hero.shape[0]
    avail = deck_mask(deck, hero.device)[None].repeat(N, 1)
    avail.scatter_(1, flops.reshape(N, 6), False)
    avail.scatter_(1, hero, False)
    others = sample_without_replacement(avail, 5 * (n - 1), M, gen).view(N, M, n - 1, 5).sort(dim=-1).values
    h = hero[:, None, None, :].expand(N, M, 1, 5)
    return torch.cat([others[:, :, :seat], h, others[:, :, seat:]], dim=2)


def enumerate_others(hero: torch.Tensor, flops: torch.Tensor, n: int, seat: int, deck) -> torch.Tensor:
    """Heads-up only: holes [N, K, 2, 5] with every possible opponent hand (K = C(cards left, 5), the same
    for every row when all rows draw from one deck); each is equally likely."""
    if n != 2:
        raise ValueError("enumeration is for heads-up small decks only")
    deck_t = torch.as_tensor(deck if deck is not None else range(NCARDS), dtype=torch.long)
    rows = []
    for i in range(hero.shape[0]):
        used = set(hero[i].tolist()) | set(flops[i].reshape(-1).tolist())
        left = [c for c in deck_t.tolist() if c not in used]
        opp = torch.tensor(list(combinations(sorted(left), 5)), dtype=torch.long)
        h = hero[i].cpu()[None].expand(opp.shape[0], 5)
        pair = torch.stack([h, opp] if seat == 0 else [opp, h], dim=1)
        rows.append(pair)
    K = rows[0].shape[0]
    if any(r.shape[0] != K for r in rows):
        raise ValueError("rows have different numbers of opponent hands")
    return torch.stack(rows).to(hero.device)


def all_hands(flops_row: torch.Tensor, deck) -> torch.Tensor:
    """Every 5-card hand from `deck` minus one flop pair [2, 3] -> [K, 5] (sorted)."""
    used = set(flops_row.reshape(-1).tolist())
    left = [c for c in (deck if deck is not None else range(NCARDS)) if int(c) not in used]
    return torch.tensor(list(combinations(sorted(int(c) for c in left), 5)), dtype=torch.long)
