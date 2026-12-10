"""Round robin on held-out boards with common random numbers.

One fixed set of deals (hands, flop pair, deal table W with R runouts) is shared by every seating,
so differences between models are paired. A policy's P(bet) at seat k depends only on seat k's own
cards and history, so each model's full profile tensor is computed once and a seating's profile is
assembled seat by seat. Seat values are exact expectations over actions given W (core's
`profile.action_values`), so the only noise is the deals and the runouts.

Default seatings: every model alone (all seats), and for each ordered pair (X, Y) with X != Y, X in
one seat and Y in all others, for every seat. vs_field[X][Y] = X's mean payoff (antes/hand) over its
seats in those seatings; heads-up this is the head-to-head result (antisymmetric).
"""
from __future__ import annotations

import time

import torch

from .estimators import mean_ci
from .games import default_device
from .sampling import sample_flops, sample_heroes, sample_others


def crn_deals(n: int, D: int, R: int = 16, split: str = "heldout", seed: int = 0, device=None, chunk: int = 65536):
    """(holes [D, n, 5], flops [D, 2, 3], W [D, 2^n, n]) on the given split."""
    from cucurucho.rules import deal_tables
    dev = default_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed) * 104729 + n)
    flops = sample_flops(D, gen, dev, split=split)
    hero = sample_heroes(flops, gen)
    holes = sample_others(hero, flops, n, 0, 1, gen)[:, 0]
    Ws = [deal_tables(holes[i:i + chunk], flops[i:i + chunk], None, R=R, gen=gen) for i in range(0, D, chunk)]
    return holes, flops, torch.cat(Ws)


def default_seatings(names: list[str], n: int) -> list[tuple[str, ...]]:
    out = [tuple([x] * n) for x in names]
    for x in names:
        for y in names:
            if x != y:
                for k in range(n):
                    s = [y] * n
                    s[k] = x
                    out.append(tuple(s))
    return out


@torch.no_grad()
def round_robin(models: dict, n: int, seatings=None, deals=None, n_deals: int = 20000, R: int = 16,
                split: str = "heldout", seed: int = 0, device=None, chunk: int = 32768, profile_fn=None,
                values_fn=None) -> dict:
    if profile_fn is None:
        from cucurucho.policy import profile_tensor as profile_fn
    if values_fn is None:
        from cucurucho.profile import action_values as values_fn
    t0 = time.time()
    if deals is None:
        holes, flops, W = crn_deals(n, n_deals, R=R, split=split, seed=seed, device=device)
    elif hasattr(deals, "W"):
        holes, flops, W = deals.holes, deals.flops, deals.W
    else:
        holes, flops, W = deals
    D = holes.shape[0]
    names = list(models)
    prof = {}
    for name, pol in models.items():  # each model's P at every seat, once
        prof[name] = torch.cat([profile_fn(pol, holes[i:i + chunk], flops[i:i + chunk], n).to(W.device).float()
                                for i in range(0, D, chunk)])
    seatings = default_seatings(names, n) if seatings is None else [tuple(s) for s in seatings]
    per_seating, vals = [], {}
    for st in seatings:
        P = torch.stack([prof[st[k]][:, k] for k in range(n)], dim=1)
        V = torch.cat([values_fn(W[i:i + chunk], P[i:i + chunk])[2] for i in range(0, D, chunk)]).double()
        vals[st] = V
        per_seating.append({"seating": list(st),
                            "values": [float(V[:, k].mean()) for k in range(n)],
                            "ci": [mean_ci(V[:, k])["ci"] for k in range(n)],
                            "zero_sum_err": float(V.sum(1).abs().max())})
    vs_field = {}
    for x in names:
        row = {}
        for y in names:
            if x == y:
                continue
            ks = [k for k in range(n) if tuple([y] * k + [x] + [y] * (n - k - 1)) in vals]
            if not ks:
                continue
            per_deal = torch.stack([vals[tuple([y] * k + [x] + [y] * (n - k - 1))][:, k] for k in ks]).mean(0)
            s = mean_ci(per_deal)
            row[y] = {"mean": s["mean"], "ci": s["ci"], "seats": ks}
        vs_field[x] = row
    self_play = {x: per_seating[i]["values"] for i, x in enumerate(names) if tuple([x] * n) in vals}
    return {"n": n, "deals": D, "R": R, "split": split, "seed": seed, "models": names, "seatings": per_seating,
            "vs_field": vs_field, "self_play_seat_values": self_play, "seconds": time.time() - t0}


def vs_field_markdown(rr: dict) -> str:
    names = rr["models"]
    head = "| hero \\ field | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    lines = []
    for x in names:
        cells = []
        for y in names:
            c = rr["vs_field"].get(x, {}).get(y)
            cells.append("—" if c is None else f"{c['mean']:+.4f} ± {c['ci']:.4f}")
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    return (f"Round robin, n = {rr['n']}, {rr['deals']} held-out deals (R = {rr['R']}), antes/hand for the hero "
            f"model (rows) against a field of the column model, averaged over the hero's seats:\n\n" + head + "\n".join(lines) + "\n")
