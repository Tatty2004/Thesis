"""Tensor-level best-response estimators (no game knowledge; see NOTES-eval.md for the derivation).

The hero sits in seat k and holds private information x (hole cards + both flops). For each of M
opponent samples y_m (the other seats' hole cards, uniform given x) the exact dynamic program gives

    reach_m(h)  = P(earlier seats produce history h | y_m)                 h in [0, 2^k)
    Q_m(h, a)   = E[hero payoff | x, y_m, h, hero plays a]                  a in {0 fold, 1 bet}

(runouts and the later seats' actions already averaged inside Q). The hero's infoset (x, h) is
conditional on x only, so the best response compares, per h, the *joint* estimates

    J(h, a) = (1/M) sum_m reach_m(h) Q_m(h, a)     ~  E_y[ reach(h | y) Q(h, a | x, y) ]

    BR value     = sum_h max_a J(h, a)
    policy value = sum_h sum_a pi(a | x, h) J(h, a)
    gain         = BR value - policy value  (>= 0 for every sample)

The max is taken over J, never per opponent sample. Because J is noisy, E[max_a J] >= max_a E[J]:
the plug-in gain is biased up. The cross-fitted split estimate picks the action on one half of the
samples and scores it on the other half (both ways, averaged); its expectation is
E[J(h, a_hat)] <= max_a E[J], so it is biased down. The truth lies between them in expectation.
"""
from __future__ import annotations

import math

import torch


def joint_values(Q: torch.Tensor, reach: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """J [B, H, 2] from Q [B, M, H, 2] and reach [B, M, H]; `weights` [B, M] (sum 1 per row) for
    enumerated (non-uniform) opponent sets, else the plain mean over M."""
    rq = reach.unsqueeze(-1) * Q
    if weights is None:
        return rq.mean(dim=1)
    return (weights[:, :, None, None] * rq).sum(dim=1)


def hero_estimates(Q: torch.Tensor, reach: torch.Tensor, p: torch.Tensor, forced: torch.Tensor | None = None,
                   weights: torch.Tensor | None = None, split: bool = True) -> dict[str, torch.Tensor]:
    """Per-hero best-response quantities, all [B] (float64).

    Q [B, M, H, 2], reach [B, M, H], p [B, H] = the hero policy's P(bet | h).
    forced [H] bool: histories where the hero has no decision (seat n-1 at h = 0 wins the pot); there
    the hero 'bets' with probability 1 in both the policy and the best response.
    weights [B, M]: exact enumeration weights (then the estimate is exact and the split is skipped).
    Returns br, pol, gain, and (if split and M >= 2 and no weights) br_split, gain_split; also
    reach_mass [B] = sum_h mean_m reach (must be 1: every opponent sample reaches exactly one h).
    """
    Q = Q.double()
    reach = reach.double()
    p = p.double().clone()
    B, M, H, _ = Q.shape
    if forced is None:
        forced = torch.zeros(H, dtype=torch.bool, device=Q.device)
    forced = forced.to(Q.device)
    p[:, forced] = 1.0
    J = joint_values(Q, reach, None if weights is None else weights.double())
    out: dict[str, torch.Tensor] = {}
    pol = (p * J[..., 1] + (1.0 - p) * J[..., 0]).sum(-1)
    best = torch.where(forced, J[..., 1], J.max(-1).values)
    out["br"] = best.sum(-1)
    out["pol"] = pol
    out["gain"] = out["br"] - pol
    if weights is None:
        out["reach_mass"] = reach.mean(1).sum(-1)
    else:
        out["reach_mass"] = (weights.double()[:, :, None] * reach).sum(1).sum(-1)
    if split and weights is None and M >= 2:
        half = M // 2
        JA = joint_values(Q[:, :half], reach[:, :half])
        JB = joint_values(Q[:, half:2 * half], reach[:, half:2 * half])
        aA = JA.argmax(-1, keepdim=True)  # action chosen on half A ...
        aB = JB.argmax(-1, keepdim=True)
        sB = JB.gather(-1, aA).squeeze(-1)  # ... scored on half B
        sA = JA.gather(-1, aB).squeeze(-1)
        cross = 0.5 * (sA + sB)
        cross = torch.where(forced, 0.5 * (JA[..., 1] + JB[..., 1]), cross)
        # Same samples (the first 2*half) for the policy value, so the split gain is paired with it.
        Jh = 0.5 * (JA + JB)
        pol_h = (p * Jh[..., 1] + (1.0 - p) * Jh[..., 0]).sum(-1)
        out["br_split"] = cross.sum(-1)
        out["gain_split"] = out["br_split"] - pol_h
    return out


def mean_ci(x: torch.Tensor | list, z: float = 1.959964) -> dict[str, float]:
    """Mean and normal-theory 95% CI half-width of i.i.d. per-hero values."""
    t = torch.as_tensor(x, dtype=torch.float64).flatten()
    n = t.numel()
    m = float(t.mean()) if n else float("nan")
    sd = float(t.std(unbiased=True)) if n > 1 else float("nan")
    hw = z * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"mean": m, "ci": hw, "sd": sd, "n": n}


def sum_ci(parts: list[dict[str, float]]) -> dict[str, float]:
    """Sum of independent estimates: means add, CI half-widths add in quadrature."""
    m = sum(p["mean"] for p in parts)
    hw = math.sqrt(sum(p["ci"] ** 2 for p in parts))
    return {"mean": m, "ci": hw}
