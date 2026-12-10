"""Exact three-seat Cucurucho games (n = 3) with independent, uniform hand lists per seat.

Hands: seat s holds one of N_s hands, independently (the hand lists come from disjoint card pools, so every
combination is a legal deal). Shares when the bettors are
    {0,1}: W01 [N0, N1] = seat 0's share (seat 1 gets 1 - W01);  {0,2}: W02 [N0, N2];  {1,2}: W12 [N1, N2];
    {0,1,2}: W3 [N0, N1, N2, 3].
Ante 1, bet 3: the pot is 6 / 9 / 12 with 1 / 2 / 3 bettors, so a lone bettor nets +2, a two-way bettor
9 W - 4, a three-way bettor 12 W - 4, and a folder -1.

Profile: one array per seat, [N_s, 4] (DESIGN.md's 2^(n-1) history columns): seat 0 uses h = 0; seat 1
h = 0 (seat 0 folded) and 1 (seat 0 bet); seat 2 h = z0 + 2 z1 in 0..3, where h = 0 is the no-contest spot
(bet probability forced to 1).

`action_values` returns, per seat, J[hand, h, a]: the seat's expected payoff contribution for that infoset and
action, with chance and the other seats' reach included and normalised so that the seat's value is
mean over its hands of sum_h sum_a pi(a | hand, h) J[hand, h, a]. Best responses take max_a per infoset.
NashConv = sum of the three seats' best-response gains.
"""
from __future__ import annotations

import time

import numpy as np

from .hu import dcfr_discount, regret_matching

H = 4  # history columns per seat (2^(n-1))
DECISIONS = {0: (0,), 1: (0, 1), 2: (1, 2, 3)}  # (seat 2, h = 0) is the no-contest spot, not a decision


def _norm_profile(profile, sizes) -> list[np.ndarray]:
    out = []
    for s, x in enumerate(profile):
        x = np.array(x, dtype=np.float64)
        if x.ndim == 1:  # seat 0 may be given as [N0]
            x = np.repeat(x[:, None], H, 1)
        if x.shape != (sizes[s], H):
            raise ValueError(f"seat {s}: profile shape {x.shape}, expected {(sizes[s], H)}")
        out.append(x)
    out[2] = out[2].copy()
    out[2][:, 0] = 1.0
    return out


class ThreeGame:
    def __init__(self, W01, W02, W12, W3):
        self.W01 = np.asarray(W01, dtype=np.float64)
        self.W02 = np.asarray(W02, dtype=np.float64)
        self.W12 = np.asarray(W12, dtype=np.float64)
        self.W3 = np.asarray(W3, dtype=np.float64)
        self.sizes = self.W3.shape[:3]
        N0, N1, N2 = self.sizes
        assert self.W01.shape == (N0, N1) and self.W02.shape == (N0, N2) and self.W12.shape == (N1, N2)
        # 3-way shares as three contiguous [N0, N1, N2] slices for the contractions
        self._W3s = [np.ascontiguousarray(self.W3[..., s]) for s in range(3)]

    # ---- action values --------------------------------------------------------------------------------
    def action_values(self, profile):
        """J0 [N0, 4, 2], J1 [N1, 4, 2], J2 [N2, 4, 2] (unused history columns are 0)."""
        x0, x1, x2 = _norm_profile(profile, self.sizes)
        N0, N1, N2 = self.sizes
        p0 = x0[:, 0]  # seat 0 bets
        q10, q11 = x1[:, 0], x1[:, 1]  # seat 1 bets after seat 0 folded / bet
        q21, q22, q23 = x2[:, 1], x2[:, 2], x2[:, 3]  # seat 2 after (bet, fold), (fold, bet), (bet, bet)
        m = np.mean
        J0 = np.zeros((N0, H, 2))
        J0[:, 0, 0] = -1.0
        J0[:, 0, 1] = ((1 - m(q11)) * ((1 - q21) * 2.0 + q21 * (9 * self.W02 - 4)).mean(1)
                       + ((9 * self.W01 - 4) * q11[None, :]).mean(1) * (1 - m(q23))
                       + 12 * np.einsum("ijk,j,k->i", self._W3s[0], q11, q23) / (N1 * N2) - 4 * m(q11) * m(q23))
        J1 = np.zeros((N1, H, 2))
        r0 = m(1 - p0)
        J1[:, 0, 0] = -r0
        J1[:, 0, 1] = r0 * ((1 - q22)[None, :] * 2.0 + q22[None, :] * (9 * self.W12 - 4)).mean(1)
        J1[:, 1, 0] = -m(p0)
        J1[:, 1, 1] = (((5 - 9 * self.W01) * p0[:, None]).mean(0) * (1 - m(q23))
                       + 12 * np.einsum("ijk,i,k->j", self._W3s[1], p0, q23) / (N0 * N2) - 4 * m(p0) * m(q23))
        J2 = np.zeros((N2, H, 2))
        J2[:, 0, :] = 2.0 * m(1 - p0) * m(1 - q10)
        J2[:, 1, 0] = -m(p0) * m(1 - q11)
        J2[:, 1, 1] = ((5 - 9 * self.W02) * p0[:, None]).mean(0) * m(1 - q11)
        J2[:, 2, 0] = -m(1 - p0) * m(q10)
        J2[:, 2, 1] = m(1 - p0) * ((5 - 9 * self.W12) * q10[:, None]).mean(0)
        J2[:, 3, 0] = -m(p0) * m(q11)
        J2[:, 3, 1] = 12 * np.einsum("ijk,i,j->k", self._W3s[2], p0, q11) / (N0 * N1) - 4 * m(p0) * m(q11)
        return [J0, J1, J2], [x0, x1, x2]

    def evaluate(self, profile) -> dict:
        """Per-seat values, best-response values and gains; NashConv = sum of gains (antes per hand)."""
        Js, xs = self.action_values(profile)
        V, BR = [], []
        for s in range(3):
            J, x = Js[s], xs[s]
            hs = list(DECISIONS[s])
            v = (x[:, hs] * J[:, hs, 1] + (1 - x[:, hs]) * J[:, hs, 0]).sum(1)
            br = J[:, hs, :].max(2).sum(1)
            if s == 2:  # the no-contest spot adds its fixed value to both
                v, br = v + J[:, 0, 1], br + J[:, 0, 1]
            V.append(float(v.mean()))
            BR.append(float(br.mean()))
        gains = [b - v for b, v in zip(BR, V)]
        return dict(values=V, br_values=BR, gains=gains, nash_conv=float(sum(gains)), value_sum=float(sum(V)))

    def nash_conv(self, profile) -> float:
        return self.evaluate(profile)["nash_conv"]

    def best_response(self, profile) -> list[np.ndarray]:
        """A pure best response for every seat to the others' strategies in `profile` (ties: bet)."""
        Js, xs = self.action_values(profile)
        out = []
        for s in range(3):
            br = np.zeros_like(xs[s])
            hs = list(DECISIONS[s])
            br[:, hs] = (Js[s][:, hs, 1] >= Js[s][:, hs, 0]).astype(np.float64)
            if s == 2:
                br[:, 0] = 1.0
            out.append(br)
        return out

    # ---- reference solvers ----------------------------------------------------------------------------
    def dcfr(self, iters: int = 5000, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0,
             check_every: int = 50, alternating: bool = True) -> dict:
        """Tabular DCFR on all infosets (each seat decides once: own reach 1, average = weighted iterate mean)."""
        xs = [np.full((n, H), 0.5) for n in self.sizes]
        xs[2][:, 0] = 1.0
        R = [np.zeros((n, H, 2)) for n in self.sizes]
        S = [np.zeros((n, H)) for n in self.sizes]
        wsum, curve, t0 = 0.0, [], time.time()
        for t in range(1, iters + 1):
            wt = float(t) ** gamma
            Js = self.action_values(xs)[0] if not alternating else None
            for s in range(3):
                if alternating:
                    Js = self.action_values(xs)[0]
                hs = list(DECISIONS[s])
                J, x = Js[s][:, hs, :], xs[s][:, hs]
                v = x * J[..., 1] + (1 - x) * J[..., 0]
                S[s] += wt * xs[s]
                R[s][:, hs] = dcfr_discount(R[s][:, hs] + (J - v[..., None]), t, alpha, beta)
                xs[s][:, hs] = regret_matching(R[s][:, hs].reshape(-1, 2)).reshape(len(x), len(hs))
            wsum += wt
            if t % check_every == 0 or t == iters:
                avg = [Ss / wsum for Ss in S]
                curve.append((t, self.nash_conv(avg)))
        avg = [Ss / wsum for Ss in S]
        out = dict(profile=avg, iterations=iters, curve=curve, seconds=time.time() - t0)
        out.update(self.evaluate(avg))
        return out

    def fictitious_play(self, iters: int = 5000, check_every: int = 50, alternating: bool = False) -> dict:
        """Classic fictitious play: every seat best-responds to the others' average strategies; averages
        move toward the best responses with step 1/(t+1). (Alternating: seats update one after another.)"""
        avg = [np.full((n, H), 0.5) for n in self.sizes]
        avg[2][:, 0] = 1.0
        curve, t0 = [], time.time()
        for t in range(1, iters + 1):
            if alternating:
                for s in range(3):
                    br = self.best_response(avg)[s]
                    avg[s] += (br - avg[s]) / (t + 1)
            else:
                brs = self.best_response(avg)
                for s in range(3):
                    avg[s] += (brs[s] - avg[s]) / (t + 1)
            if t % check_every == 0 or t == iters:
                curve.append((t, self.nash_conv(avg)))
        out = dict(profile=[a.copy() for a in avg], iterations=iters, curve=curve, seconds=time.time() - t0)
        out.update(self.evaluate(avg))
        return out
