"""TablePolicy: bet probabilities looked up by hand, and reading any Policy into such tables.

    TablePolicy(n, hands [N,5], probs [n, 2^(n-1), N], name)
        prob_bet(holes, flops, n, seat, h) = probs[seat, h, index of the hole cards in `hands`]
        (the flops are ignored: exact games have one fixed flop pair). Unknown hands raise.
    read_table(policy, hands [N,5], flops [2,3], n, seat) -> [2^seat, N] bet probabilities

Saved as policy.json {"kind": "cucurucho.exact.table:TablePolicy", "args": {...}} + table.pt.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

KIND = "cucurucho.exact.table:TablePolicy"


def hand_keys(holes: torch.Tensor) -> torch.Tensor:
    """int64 bitmask of each 5-card hand (order-free)."""
    holes = torch.as_tensor(holes).long()
    return (torch.ones_like(holes) << holes).sum(-1)


class TablePolicy:
    def __init__(self, n: int, hands, probs, name: str = "table"):
        self.n, self.name = int(n), name
        self.hands = torch.as_tensor(hands).long().cpu()
        self.probs = torch.as_tensor(probs, dtype=torch.float32).cpu()
        if self.probs.shape != (self.n, 2 ** (self.n - 1), self.hands.shape[0]):
            raise ValueError(f"probs must be [n, 2^(n-1), N], got {tuple(self.probs.shape)}")
        keys = hand_keys(self.hands)
        self._keys, self._order = torch.sort(keys)
        if bool((self._keys[1:] == self._keys[:-1]).any()):
            raise ValueError("duplicate hands")

    def index(self, holes) -> torch.Tensor:
        k = hand_keys(torch.as_tensor(holes).reshape(-1, 5).cpu())
        pos = torch.searchsorted(self._keys, k).clamp(max=len(self._keys) - 1)
        if bool((self._keys[pos] != k).any()):
            raise KeyError("a hand is not in the table")
        return self._order[pos]

    def prob_bet(self, holes, flops, n, seat, h) -> torch.Tensor:
        holes = torch.as_tensor(holes)
        dev = holes.device
        idx = self.index(holes)
        B = idx.shape[0]
        s = torch.as_tensor(seat).long().cpu().expand(B)
        hh = torch.as_tensor(h).long().cpu().expand(B)
        p = self.probs[s, hh, idx]
        p = torch.where((s == self.n - 1) & (hh == 0), torch.ones_like(p), p)
        return p.to(dev)

    def save(self, d) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"hands": self.hands, "probs": self.probs}, d / "table.pt")
        (d / "policy.json").write_text(json.dumps({"kind": KIND, "args": {"n": self.n, "name": self.name}}) + "\n")

    @classmethod
    def load(cls, d, **_) -> "TablePolicy":
        d = Path(d)
        spec = json.loads((d / "policy.json").read_text())
        blob = torch.load(d / "table.pt", map_location="cpu", weights_only=True)
        return cls(spec["args"]["n"], blob["hands"], blob["probs"], name=spec["args"].get("name", "table"))


@torch.no_grad()
def read_table(policy, hands, flops, n: int, seat: int) -> torch.Tensor:
    """[2^seat, N]: the policy's bet probability for each hand at each history of `seat`."""
    hands = torch.as_tensor(hands).long()
    N = hands.shape[0]
    f = torch.as_tensor(flops).long().reshape(1, 2, 3).expand(N, 2, 3)
    out = torch.zeros(2 ** seat, N, dtype=torch.float64)
    for h in range(2 ** seat):
        if seat == n - 1 and h == 0:
            out[h] = 1.0
            continue
        out[h] = torch.as_tensor(policy.prob_bet(hands, f, n, seat, h)).double().cpu().reshape(N)
    return out
