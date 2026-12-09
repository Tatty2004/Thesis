"""Monte Carlo best response, NashConv and heads-up exploitability (DESIGN.md "Evaluation").

For seat k: sample heroes (hand + flop pair; held-out boards by default), M opponent hand sets per
hero, deal tables W with R runouts, the profile P from the policies, then core's exact
`profile.action_values` gives Q and reach for every (opponent sample, history). The per-hero
estimates (estimators.hero_estimates) are averaged over heroes with 95% CIs. NashConv sums the
per-seat gains; heads-up exploitability = NashConv / 2.
"""
from __future__ import annotations

import time

import torch

from .estimators import hero_estimates, mean_ci, sum_ci
from .games import FullGame, default_device


def _as_list(policies, n):
    if isinstance(policies, (list, tuple)):
        if len(policies) != n:
            raise ValueError(f"need {n} policies (one per seat), got {len(policies)}")
        return list(policies)
    return [policies] * n


def _profile(policies, holes, flops, n, profile_fn=None):
    if profile_fn is None:
        from cucurucho.policy import profile_tensor as profile_fn
    pol = policies[0] if all(p is policies[0] for p in policies) else policies
    return profile_fn(pol, holes, flops, n)


def _values(W, P, values_fn=None):
    if values_fn is None:
        from cucurucho.profile import action_values as values_fn
    return values_fn(W, P)


@torch.no_grad()
def br_gains(policies, n: int, seat: int, hero_samples=1000, M=256, R: int = 16, split: str = "heldout",
             game=None, seed: int = 0, device=None, chunk_deals: int = 131072, profile_fn=None, values_fn=None,
             keep: bool = False) -> dict:
    """Best-response gain of `seat` against the others' policies (one Policy for all seats, or a list).

    hero_samples: int, or 'all' (small games); M: int, or 'all' (heads-up small games: exact).
    Returns means and 95% CI half-widths (antes per hand): gain (plug-in, biased up), gain_split
    (cross-fitted, biased down), value (the policy's own value for the seat), br_value, br_value_split,
    plus diagnostics: reach_mass_err (should be ~0), pol_vs_V (the J-based policy value against core's V).
    """
    t0 = time.time()
    dev = default_device(device) if game is None else game.device
    game = game or FullGame(n, split=split, R=R, device=dev)
    pols = _as_list(policies, n)
    gen = torch.Generator(device=dev).manual_seed(int(seed) * 7919 + 101 * seat + 1)
    hero, flops = game.heroes(hero_samples, gen)
    N = hero.shape[0]
    Hk = 2 ** seat
    forced = torch.zeros(Hk, dtype=torch.bool, device=dev)
    if seat == n - 1:
        forced[0] = True
    m_eff = (game.others(hero[:1], flops[:1], seat, M, gen)[0].shape[1]) if M == "all" else int(M)
    c = max(1, chunk_deals // m_eff)
    parts: dict[str, list] = {}
    diag = {"reach_mass_err": 0.0, "pol_vs_V": 0.0}
    for i in range(0, N, c):
        h_c, f_c = hero[i:i + c], flops[i:i + c]
        holes, w = game.others(h_c, f_c, seat, M, gen)
        b, mm = holes.shape[0], holes.shape[1]
        hf = holes.reshape(b * mm, n, 5)
        ff = f_c[:, None].expand(b, mm, 2, 3).reshape(b * mm, 2, 3)
        W = game.tables(hf, ff, gen)
        P = _profile(pols, hf, ff, n, profile_fn).to(W.device)
        Q, reach, V = _values(W, P, values_fn)
        Qk = Q[:, seat, :Hk].reshape(b, mm, Hk, 2)
        rk = reach[:, seat, :Hk].reshape(b, mm, Hk)
        pk = P[:, seat, :Hk].reshape(b, mm, Hk)[:, 0]
        est = hero_estimates(Qk, rk, pk, forced, weights=w, split=(w is None))
        Vk = V[:, seat].double().reshape(b, mm)
        Vm = Vk.mean(1) if w is None else (w * Vk).sum(1)
        diag["reach_mass_err"] = max(diag["reach_mass_err"], float((est["reach_mass"] - 1).abs().max()))
        diag["pol_vs_V"] = max(diag["pol_vs_V"], float((est["pol"] - Vm).abs().max()))
        for k, v in est.items():
            parts.setdefault(k, []).append(v.cpu())
    cat = {k: torch.cat(v) for k, v in parts.items()}
    out = {"seat": seat, "n": n, "hero_samples": N, "M": m_eff, "R": getattr(game, "R", R),
           "exact": hero_samples == "all" and M == "all" and getattr(game, "R", 0) is None,
           "game": game.describe(), "seed": seed}
    for key, name in (("gain", "gain"), ("gain_split", "gain_split"), ("pol", "value"), ("br", "br_value"),
                      ("br_split", "br_value_split")):
        if key in cat:
            s = mean_ci(cat[key])
            out[name], out[name + "_ci"] = s["mean"], s["ci"]
    out.update(diag)
    out["seconds"] = time.time() - t0
    if keep:
        out["per_hero"] = {k: v.numpy() for k, v in cat.items()}
        out["heroes"] = hero.cpu().numpy()
        out["flops"] = flops.cpu().numpy()
    return out


def nash_conv(policies, n: int, seats=None, **kw) -> dict:
    """Per-seat best-response gains and their sum (plug-in and split), CIs in quadrature (seats use
    independent samples). Heads-up: exploitability = NashConv / 2."""
    seats = list(range(n)) if seats is None else list(seats)
    per = [br_gains(policies, n, s, **kw) for s in seats]
    out = {"n": n, "seats": per}
    tot = sum_ci([{"mean": p["gain"], "ci": p["gain_ci"]} for p in per])
    out["nash_conv"], out["nash_conv_ci"] = tot["mean"], tot["ci"]
    if all("gain_split" in p for p in per):
        tot_s = sum_ci([{"mean": p["gain_split"], "ci": p["gain_split_ci"]} for p in per])
        out["nash_conv_split"], out["nash_conv_split_ci"] = tot_s["mean"], tot_s["ci"]
    vals = sum_ci([{"mean": p["value"], "ci": p["value_ci"]} for p in per])
    out["value_sum"], out["value_sum_ci"] = vals["mean"], vals["ci"]  # zero-sum check: ~0
    if n == 2 and len(seats) == 2:
        out["exploitability"] = out["nash_conv"] / 2
        out["exploitability_ci"] = out["nash_conv_ci"] / 2
        if "nash_conv_split" in out:
            out["exploitability_split"] = out["nash_conv_split"] / 2
            out["exploitability_split_ci"] = out["nash_conv_split_ci"] / 2
    out["seconds"] = sum(p["seconds"] for p in per)
    return out
