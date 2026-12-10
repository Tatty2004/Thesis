"""Model C's policy (a strategy table over buckets) and the pot-odds threshold baseline.

BucketPolicy(tables, bucketers): for table size n, P(bet | seat, h, hand, flops) = tables[n][seat, h, c]
with c = bucketers[n](hand, flops). Saved as a directory: policy.json (kind "bucket", the bucketers'
dicts) + tables.pt.

ThresholdPolicy(margin): bet iff share_j >= (1 + margin) / (2 + j), where j = (players who already bet)
+ (players still to act after this seat), everyone who could still contest the pot, and share_j is the
hand's expected pot fraction against j random hands (features.equity_features). That is the pot odds
of betting if all j of them bet: betting costs n (the starting pot) and the pot is then n (2 + j), so
EV(bet) - EV(fold) = n (share_j (2 + j) - 1). Seat n-1 with no earlier bettor wins without acting (1).

Both compute equity features on the device of the cards. Features are the expensive part, so both
keep a small cache keyed by the exact card tensors: callers that ask for every history of one seat
(core's profile_tensor) pay for the features once. `profile(holes [B,n,5], flops, n)` fills the whole
P [B, n, 2^(n-1)] with one feature pass over all seats.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from cucurucho.features import equity_features, feature_index
from cucurucho.tabular.buckets import bucketer_from_dict


def _as_index(x, B: int, device) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.long, device=device)
    return t.expand(B) if t.dim() == 0 else t


class _CardCache:
    """Remembers f(holes, flops) for the last few exact card tensors (compared in full)."""

    def __init__(self, size: int = 4):
        self.size, self.items = size, []

    def get(self, holes, flops, tag, fn):
        for h, f, t, val in self.items:
            if t == tag and h.shape == holes.shape and h.device == holes.device and torch.equal(h, holes) \
                    and torch.equal(f, flops):
                return val
        val = fn()
        self.items.insert(0, (holes.clone(), flops.clone(), tag, val))
        del self.items[self.size:]
        return val


class BucketPolicy:
    kind = "bucket"

    def __init__(self, tables: dict, bucketers: dict, name: str = "modelC"):
        self.tables = {int(n): torch.as_tensor(t, dtype=torch.float32).cpu() for n, t in tables.items()}
        self.bucketers = {int(n): b for n, b in bucketers.items()}
        self.name = name
        self._cache = _CardCache()

    def buckets(self, holes, flops, n: int) -> torch.Tensor:
        holes = torch.as_tensor(holes, dtype=torch.long)
        flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
        return self._cache.get(holes, flops, n, lambda: self.bucketers[n](holes, flops))

    def prob_bet(self, holes, flops, n: int, seat, h) -> torch.Tensor:
        n = int(n)
        holes = torch.as_tensor(holes, dtype=torch.long)
        c = self.buckets(holes, flops, n)
        B, dev = holes.shape[0], holes.device
        T = self.tables[n].to(dev)
        return T[_as_index(seat, B, dev), _as_index(h, B, dev), c]

    def profile(self, holes, flops, n: int) -> torch.Tensor:
        """P [B, n, 2^(n-1)] for every seat and history, one feature pass for all seats."""
        holes = torch.as_tensor(holes, dtype=torch.long)
        flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
        B = holes.shape[0]
        c = self.bucketers[n](holes.reshape(B * n, 5), flops.repeat_interleave(n, 0)).reshape(B, n)
        T = self.tables[n].to(holes.device)
        return torch.stack([T[k][:, c[:, k]].T for k in range(n)], 1)

    def save(self, d) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({str(n): t for n, t in self.tables.items()}, d / "tables.pt")
        (d / "policy.json").write_text(json.dumps({
            "kind": self.kind, "module": "cucurucho.tabular.policy", "class": "BucketPolicy", "name": self.name,
            "args": {"bucketers": {str(n): b.to_dict() for n, b in self.bucketers.items()}}}, indent=1))

    @classmethod
    def load(cls, d) -> "BucketPolicy":
        d = Path(d)
        meta = json.loads((d / "policy.json").read_text())
        tables = {int(n): t for n, t in torch.load(d / "tables.pt", map_location="cpu").items()}
        bucketers = {int(n): bucketer_from_dict(b) for n, b in meta["args"]["bucketers"].items()}
        return cls(tables, bucketers, name=meta.get("name", "modelC"))


class ThresholdPolicy:
    kind = "threshold"

    def __init__(self, margin: float = 0.0, samples: int = 512, salt: int = 0, deck=None, name: str | None = None):
        self.margin, self.samples, self.salt = float(margin), int(samples), int(salt)
        self.deck = None if deck is None else [int(c) for c in deck]
        self.name = name or f"threshold{'' if margin == 0 else f'_m{margin:g}'}"
        self._cache = _CardCache()

    def features(self, holes, flops, n: int) -> torch.Tensor:
        holes = torch.as_tensor(holes, dtype=torch.long)
        flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
        return self._cache.get(holes, flops, n, lambda: equity_features(
            holes, flops, n, samples=self.samples, salt=self.salt, deck=self.deck))

    def _decide(self, F, n: int, seat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        bettors = torch.zeros_like(h)
        for j in range(n - 1):
            bettors += (h >> j) & 1
        j = bettors + (n - 1 - seat)
        share = torch.zeros(F.shape[0], dtype=torch.float32, device=F.device)
        for jj in range(1, n):
            sel = j == jj
            if bool(sel.any()):
                share[sel] = F[sel, feature_index(n, "share", jj)]
        p = (share >= (1.0 + self.margin) / (2.0 + j.float())).float()
        return torch.where(j == 0, torch.ones_like(p), p)

    def prob_bet(self, holes, flops, n: int, seat, h) -> torch.Tensor:
        n = int(n)
        holes = torch.as_tensor(holes, dtype=torch.long)
        F = self.features(holes, flops, n)
        B, dev = holes.shape[0], holes.device
        return self._decide(F, n, _as_index(seat, B, dev), _as_index(h, B, dev))

    def profile(self, holes, flops, n: int) -> torch.Tensor:
        holes = torch.as_tensor(holes, dtype=torch.long)
        flops = torch.as_tensor(flops, dtype=torch.long, device=holes.device)
        B, H = holes.shape[0], 2 ** (n - 1)
        F = equity_features(holes.reshape(B * n, 5), flops.repeat_interleave(n, 0), n, samples=self.samples,
                            salt=self.salt, deck=self.deck).reshape(B, n, -1)
        P = torch.ones(B, n, H, dtype=torch.float32, device=holes.device)
        for k in range(n):
            for hh in range(2 ** k):
                P[:, k, hh] = self._decide(F[:, k], n, torch.full((B,), k, device=holes.device),
                                           torch.full((B,), hh, device=holes.device))
        return P

    def save(self, d) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / "policy.json").write_text(json.dumps({
            "kind": self.kind, "module": "cucurucho.tabular.policy", "class": "ThresholdPolicy", "name": self.name,
            "args": {"margin": self.margin, "samples": self.samples, "salt": self.salt, "deck": self.deck}}, indent=1))

    @classmethod
    def load(cls, d) -> "ThresholdPolicy":
        meta = json.loads((Path(d) / "policy.json").read_text())
        return cls(name=meta.get("name"), **meta["args"])
