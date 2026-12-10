"""The Policy protocol, the profile tensor P, and saving/loading policies.

    class Policy(Protocol): name; prob_bet(holes [B,5], flops [B,2,3], n, seat, h) -> Tensor [B]
    profile_tensor(policy | [policy per seat], holes [B,n,5], flops [B,2,3], n) -> P [B, n, 2^(n-1)]
        P[b, k, h] = P(seat k bets at history h); entries h >= 2^k are 0; the no-contest slot (n-1, 0) is 1.
        A single policy with a `profile(holes, flops, n)` method fills P itself (one feature pass).
    save_policy(policy, dir); load_policy(dir) -> Policy
        dir/policy.json names the class, either {"kind": "module:Class", ...} or
        {"module": ..., "class": ...}; the class's `load(dir)` reads the rest.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Protocol

import torch


class Policy(Protocol):
    name: str

    def prob_bet(self, holes, flops, n, seat, h) -> torch.Tensor: ...


def _fix(P: torch.Tensor, n: int) -> torch.Tensor:
    for k in range(n):
        P[:, k, 2 ** k:] = 0.0
    P[:, n - 1, 0] = 1.0
    return P


def profile_tensor(policy, holes, flops, n: int) -> torch.Tensor:
    holes = torch.as_tensor(holes).long()
    flops = torch.as_tensor(flops, device=holes.device).long()
    B = holes.shape[0]
    if holes.shape[1:] != (n, 5):
        raise ValueError(f"holes must be [B, {n}, 5], got {tuple(holes.shape)}")
    if not isinstance(policy, (list, tuple)) and hasattr(policy, "profile"):
        P = torch.as_tensor(policy.profile(holes, flops, n)).float().clone()
        if P.shape != (B, n, 2 ** (n - 1)):
            raise ValueError(f"{policy!r}.profile returned {tuple(P.shape)}")
        return _fix(P, n)
    pols = list(policy) if isinstance(policy, (list, tuple)) else [policy] * n
    if len(pols) != n:
        raise ValueError(f"need one policy per seat ({n}), got {len(pols)}")
    P = torch.zeros(B, n, 2 ** (n - 1), device=holes.device)
    for k in range(n):
        for h in range(2 ** k):
            if k == n - 1 and h == 0:
                continue
            p = pols[k].prob_bet(holes[:, k], flops, n, k, h)
            P[:, k, h] = torch.as_tensor(p, device=holes.device).float().reshape(B)
    return _fix(P, n)


def save_policy(policy, d) -> None:
    policy.save(d)


def _resolve_class(spec: dict):
    kind = spec.get("kind", "")
    if ":" in kind:
        mod, cls = kind.split(":", 1)
    elif "module" in spec and "class" in spec:
        mod, cls = spec["module"], spec["class"]
    else:
        raise ValueError(f"policy.json names no class: {spec}")
    if not mod.startswith("cucurucho."):
        raise ValueError(f"refusing to load a policy class outside cucurucho: {mod}")
    return getattr(importlib.import_module(mod), cls)


def load_policy(d, **kw):
    d = Path(d)
    spec = json.loads((d / "policy.json").read_text())
    return _resolve_class(spec).load(d, **kw)
