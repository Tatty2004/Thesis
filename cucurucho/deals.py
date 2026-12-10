"""Deals for training and evaluation: random full-deck deals with their deal tables, opponents for a
fixed hero, canonical flop pairs and the held-out flop split.

    Deals(holes [B,n,5], flops [B,2,3], W [B,2^n,n] float32)
    FullDealSource(n, R=64, split="train"|"heldout"|"any", device).sample(B, gen) -> Deals
    sample_opponents(hero_hole [B,5], flops [B,2,3], n, seat, M, gen) -> holes [B,M,n,5]
    canonical_flop_pair(flops [2,3]) -> tuple (invariant to suit permutation, card order, board swap)
    is_heldout(flops [B,2,3], salt, frac) -> bool [B]  (a fixed ~frac of strategically distinct flop pairs)
    TEST_FLOP_PAIRS: three held-out flop pairs ("QhJh4c/9s8s2d" style)

Random cards are drawn with `torch.rand(..., generator=gen)` on gen's device, so a seeded generator gives
the same deals on every run on that device.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import permutations
from typing import Protocol

import numpy as np
import torch

from .cards import format_flops, parse_flops
from .rules import deal_tables


@dataclass
class Deals:
    holes: torch.Tensor
    flops: torch.Tensor
    W: torch.Tensor

    def to(self, device) -> "Deals":
        return Deals(self.holes.to(device), self.flops.to(device), self.W.to(device))


class DealSource(Protocol):
    n: int
    device: torch.device

    def sample(self, B: int, gen: torch.Generator) -> Deals: ...


def _gen_device(gen):
    return gen.device if gen is not None else torch.device("cpu")


def random_cards(B: int, k: int, gen=None, device=None, avoid: torch.Tensor | None = None) -> torch.Tensor:
    """B rows of k distinct cards from the 52, avoiding the cards in `avoid` [B, a] (long [B, k])."""
    gdev = _gen_device(gen)
    keys = torch.rand(B, 52, generator=gen, device=gdev)
    if avoid is not None:
        keys.scatter_(1, avoid.to(gdev).long(), -1.0)
    out = keys.topk(k, dim=1).indices
    return out.to(device if device is not None else gdev)


# ---- canonical flop pairs and the held-out split ------------------------------------------------------------
_PERMS = np.array(list(permutations(range(4))), dtype=np.int64)  # 24 suit permutations


def _canon_keys(flops: np.ndarray) -> np.ndarray:
    """int64 [B]: the smallest encoding over suit permutations and the board swap (cards sorted in a flop)."""
    f = np.asarray(flops, dtype=np.int64).reshape(-1, 2, 3)
    B = f.shape[0]
    r, s = f // 4, f % 4
    # mapped[b, p] = 4 r + perm_p[s]
    mapped = 4 * r[:, None] + _PERMS[:, s].transpose(1, 0, 2, 3)          # [B, 24, 2, 3]
    srt = np.sort(mapped, -1)
    code = srt[..., 0] * 2704 + srt[..., 1] * 52 + srt[..., 2]            # [B, 24, 2] < 52^3
    lo, hi = np.minimum(code[..., 0], code[..., 1]), np.maximum(code[..., 0], code[..., 1])
    return (lo * 140608 + hi).min(1)                                       # board swap: unordered pair


def canonical_flop_pair(flops) -> tuple:
    """Canonical form of one flop pair: ((a, b, c), (d, e, f)) sorted cards of the smaller flop first."""
    if isinstance(flops, str):
        flops = parse_flops(flops)
    key = int(_canon_keys(np.asarray(flops)[None])[0])
    lo, hi = divmod(key, 140608)

    def dec(c):
        return (c // 2704, c // 52 % 52, c % 52)
    return dec(lo), dec(hi)


def _salt_seed(salt: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.blake2b(salt.encode(), digest_size=8).digest(), "little"))


def _splitmix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def is_heldout(flops, salt: str = "cucurucho-0", frac: float = 0.05):
    """bool [B]: flop pair in the held-out set (a deterministic hash of its canonical form).
    numpy in -> numpy out; torch in -> torch bool on the same device."""
    is_t = isinstance(flops, torch.Tensor)
    f = flops.detach().cpu().numpy() if is_t else np.asarray(flops)
    keys = _canon_keys(f).astype(np.uint64)
    with np.errstate(over="ignore"):
        u = (_splitmix(keys ^ _salt_seed(salt)) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    out = u < frac
    return torch.as_tensor(out, device=flops.device) if is_t else out


def _find_test_pairs(k: int = 3) -> tuple[str, ...]:
    rng = np.random.default_rng(20261209)
    found = []
    while len(found) < k:
        f = rng.permutation(52)[:6].reshape(1, 2, 3)
        if is_heldout(f)[0]:
            found.append(format_flops(f[0]))
    return tuple(found)


TEST_FLOP_PAIRS = _find_test_pairs()


# ---- sources -------------------------------------------------------------------------------------------------
class FullDealSource:
    """Uniform deals of the full 52-card game for n players; W from R sampled runouts per deal."""

    def __init__(self, n: int, R: int = 64, split: str = "train", device="cuda", salt: str = "cucurucho-0",
                 frac: float = 0.05):
        if not 2 <= n <= 6:
            raise ValueError("n must be 2..6")
        if split not in ("train", "heldout", "any"):
            raise ValueError(f"bad split {split!r}")
        self.n, self.R, self.split = n, R, split
        self.device = torch.device(device)
        self.salt, self.frac = salt, frac

    def _keep(self, flops: torch.Tensor) -> torch.Tensor:
        if self.split == "any":
            return torch.ones(flops.shape[0], dtype=torch.bool, device=flops.device)
        ho = is_heldout(flops, self.salt, self.frac)
        return ho if self.split == "heldout" else ~ho

    def sample(self, B: int, gen: torch.Generator | None = None) -> Deals:
        n = self.n
        rows, have = [], 0
        while have < B:
            m = max(B - have, 16)
            if self.split == "heldout":
                m = int(m / self.frac * 1.3) + 16
            c = random_cards(m, 5 * n + 6, gen)
            keep = self._keep(c[:, 5 * n:].reshape(m, 2, 3))
            c = c[keep][: B - have]
            rows.append(c)
            have += c.shape[0]
        c = torch.cat(rows).to(self.device)
        holes = c[:, : 5 * n].reshape(B, n, 5)
        flops = c[:, 5 * n:].reshape(B, 2, 3)
        ro = _sample_runouts_gen(holes, flops, self.R, gen)
        W = deal_tables(holes, flops, runouts=ro)
        return Deals(holes, flops, W.float())


def _sample_runouts_gen(holes, flops, R, gen):
    """R runouts per deal drawn with gen (on gen's device), returned on the deals' device."""
    B = holes.shape[0]
    used = torch.cat([holes.reshape(B, -1), flops.reshape(B, -1)], 1)
    gdev = _gen_device(gen)
    keys = torch.rand(B, R, 52, generator=gen, device=gdev)
    keys.scatter_(2, used.to(gdev)[:, None, :].expand(B, R, used.shape[1]), -1.0)
    return keys.topk(4, dim=-1).indices.to(holes.device)


def sample_opponents(hero_hole, flops, n: int, seat: int, M: int, gen=None):
    """holes [B, M, n, 5]: the hero's hole at `seat`, the other n-1 hands uniform from the cards left."""
    hero_hole = torch.as_tensor(hero_hole).long()
    flops = torch.as_tensor(flops, device=hero_hole.device).long()
    B = hero_hole.shape[0]
    dev = hero_hole.device
    used = torch.cat([hero_hole, flops.reshape(B, 6)], 1)
    used = used[:, None, :].expand(B, M, 11).reshape(B * M, 11)
    others = random_cards(B * M, 5 * (n - 1), gen, device=dev, avoid=used).reshape(B, M, n - 1, 5)
    hero = hero_hole[:, None, None, :].expand(B, M, 1, 5)
    return torch.cat([others[:, :, :seat], hero, others[:, :, seat:]], 2)
