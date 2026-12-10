"""Exact two-seat Cucurucho games (n = 2) on a finite list of deals.

Seat 0 bets with probability x_i holding hand i, or folds (then seat 1 wins without acting). After a bet,
seat 1 holding hand j bets (calls) with probability y_j, or folds. Ante 1, bet 2:
    seat 0 folds                  u0 = -1
    seat 0 bets, seat 1 folds     u0 = +1
    both bet                      u0 = 6 W0 - 3      (W0 = seat 0's expected pot share over the runouts)
so for deal weights w (summing to 1) over the valid pairs (i, j),
    u0(x, y) = -1 + b.x + x.A y,   A_ij = w_ij (6 W0_ij - 4),   b_i = 2 sum_j w_ij.
The game is zero-sum, so u1 = -u0. Best responses are per-hand thresholds on a linear function, and both
seats' equilibria come from one LP each (sequence form on a box: each seat decides once).

Exploitability (DESIGN.md) = (gain0 + gain1) / 2, where gain_k = BR_k - u_k.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def regret_matching(R: np.ndarray) -> np.ndarray:
    """Bet probability from regrets R [N, 2] (columns: fold, bet); uniform where no regret is positive."""
    pos = np.maximum(R, 0.0)
    tot = pos.sum(1)
    return np.where(tot > 0, pos[:, 1] / np.where(tot > 0, tot, 1.0), 0.5)


def dcfr_discount(R: np.ndarray, t: int, alpha: float, beta: float) -> np.ndarray:
    """After iteration t: positive regrets x t^alpha/(t^alpha+1), negative x t^beta/(t^beta+1) (as core/solvers/cfr.py)."""
    pos = t ** alpha / (t ** alpha + 1.0)
    neg = t ** beta / (t ** beta + 1.0)
    return np.where(R > 0, R * pos, R * neg)


class HUGame:
    """A two-seat game given by its deal list: pairs (I[d], J[d]) with weights w[d] and seat 0's share W0[d]."""

    def __init__(self, I, J, W0, n0: int | None = None, n1: int | None = None, w=None):
        I = np.asarray(I, dtype=np.int64)
        J = np.asarray(J, dtype=np.int64)
        W0 = np.asarray(W0, dtype=np.float64)
        self.n0 = int(n0 if n0 is not None else I.max() + 1)
        self.n1 = int(n1 if n1 is not None else J.max() + 1)
        w = np.full(len(I), 1.0 / len(I)) if w is None else np.asarray(w, dtype=np.float64) / np.sum(w)
        self.I, self.J, self.W0, self.w = I, J, W0, w
        self.A = sp.csr_matrix((w * (6.0 * W0 - 4.0), (I, J)), shape=(self.n0, self.n1))
        self.AT = self.A.T.tocsr()
        self.p0 = np.bincount(I, weights=w, minlength=self.n0)  # probability seat 0 holds hand i
        self.p1 = np.bincount(J, weights=w, minlength=self.n1)
        self.b = 2.0 * self.p0
        self.R1 = sp.csr_matrix((w, (J, I)), shape=(self.n1, self.n0))  # R1 @ x: seat 1's reach per hand

    # ---- values -------------------------------------------------------------------------------------
    def value(self, x, y) -> float:
        """Seat 0's expected payoff (seat 1's is minus this)."""
        x = np.asarray(x, dtype=np.float64)
        return float(-1.0 + self.b @ x + x @ (self.A @ np.asarray(y, dtype=np.float64)))

    def action_values(self, x, y):
        """Counterfactual action values (chance and opponent reach included), columns (fold, bet):
        J0 [n0, 2] for seat 0, J1 [n1, 2] for seat 1 after a bet. u0 = sum_i x J0[:,1] + (1-x) J0[:,0]."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        J0 = np.stack([-self.p0, self.p0 + self.A @ y], 1)  # bet: 1 + y (6 W0 - 4) per deal
        reach = self.R1 @ x
        J1 = np.stack([-reach, -reach - self.AT @ x], 1)  # call: u1 = 3 - 6 W0 = -1 - (6 W0 - 4)
        return J0, J1

    def evaluate(self, x, y) -> dict:
        """Values, best-response values, gains and exploitability of the profile (x, y), in antes per hand."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        v = self.value(x, y)
        br0 = float(-1.0 + np.maximum(0.0, self.b + self.A @ y).sum())
        min0 = float(-1.0 + self.b @ x + np.minimum(0.0, self.AT @ x).sum())
        g0, g1 = br0 - v, v - min0
        return dict(value0=v, value1=-v, br0=br0, br1=-min0, gain0=g0, gain1=g1, nash_conv=g0 + g1,
                    exploitability=(g0 + g1) / 2.0)

    def exploitability(self, x, y) -> float:
        return self.evaluate(x, y)["exploitability"]

    # ---- solvers ------------------------------------------------------------------------------------
    def solve_lp(self) -> dict:
        """Both seats' equilibrium strategies from one LP each (HiGHS). Costs are scaled so the largest
        matrix entry is 1 (HiGHS tolerances are absolute, see CLAUDE.md gotchas)."""
        scale = 1.0 / abs(self.A).max()
        A, b = self.A * scale, self.b * scale
        n0, n1 = self.n0, self.n1
        t0 = time.time()
        # seat 0: max b.x + sum_j z_j  s.t.  z_j <= (A^T x)_j,  z_j <= 0,  0 <= x <= 1
        res0 = linprog(np.concatenate([-b, -np.ones(n1)]),
                       A_ub=sp.hstack([-A.T, sp.identity(n1)]).tocsr(), b_ub=np.zeros(n1),
                       bounds=[(0, 1)] * n0 + [(None, 0)] * n1, method="highs")
        # seat 1: min sum_i t_i  s.t.  t_i >= b_i + (A y)_i,  t_i >= 0,  0 <= y <= 1
        res1 = linprog(np.concatenate([np.zeros(n1), np.ones(n0)]),
                       A_ub=sp.hstack([A, -sp.identity(n0)]).tocsr(), b_ub=-b,
                       bounds=[(0, 1)] * n1 + [(0, None)] * n0, method="highs")
        if res0.status != 0 or res1.status != 0:
            raise RuntimeError(f"LP failed: {res0.message} / {res1.message}")
        x = np.clip(res0.x[:n0], 0.0, 1.0)
        y = np.clip(res1.x[:n1], 0.0, 1.0)
        out = dict(x=x, y=y, value0_lp0=float(-1.0 - res0.fun / scale), value0_lp1=float(-1.0 + res1.fun / scale),
                   seconds=time.time() - t0)
        out.update(self.evaluate(x, y))
        return out

    def dcfr(self, iters: int = 20000, alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0,
             target: float = 1e-9, check_every: int = 50) -> dict:
        """DCFR with alternating updates (seat 0, then seat 1 against the new x). Each seat decides once,
        so its own reach is 1 and the average strategy is the t^gamma-weighted mean of the iterates."""
        R0 = np.zeros((self.n0, 2))
        R1 = np.zeros((self.n1, 2))
        S0 = np.zeros(self.n0)
        S1 = np.zeros(self.n1)
        wsum = 0.0
        x = np.full(self.n0, 0.5)
        y = np.full(self.n1, 0.5)
        curve = []
        t0 = time.time()
        for t in range(1, iters + 1):
            wt = float(t) ** gamma
            J0, _ = self.action_values(x, y)
            v = x * J0[:, 1] + (1 - x) * J0[:, 0]
            S0 += wt * x
            R0 = dcfr_discount(R0 + (J0 - v[:, None]), t, alpha, beta)
            x = regret_matching(R0)
            _, J1 = self.action_values(x, y)
            v = y * J1[:, 1] + (1 - y) * J1[:, 0]
            S1 += wt * y
            R1 = dcfr_discount(R1 + (J1 - v[:, None]), t, alpha, beta)
            y = regret_matching(R1)
            wsum += wt
            if t % check_every == 0 or t == iters:
                e = self.exploitability(S0 / wsum, S1 / wsum)
                curve.append((t, e))
                if e <= target:
                    break
        xa, ya = S0 / wsum, S1 / wsum
        out = dict(x=xa, y=ya, iterations=t, curve=curve, seconds=time.time() - t0)
        out.update(self.evaluate(xa, ya))
        return out
