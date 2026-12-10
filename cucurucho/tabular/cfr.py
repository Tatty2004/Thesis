"""Tabular CFR over a dataset of Cucurucho deals: model C's solver (DESIGN.md, PLAN.md section 3).

Abstract infoset I = (seat k, history h, bucket c). A strategy is a table sigma [n, 2^(n-1), K] of bet
probabilities (entries h >= 2^k unused; seat n-1 at h = 0 has no decision and is pinned to 1).

A dataset is D deals with deal tables W [D, 2^n, n] and bucket ids [D, n] (seat k's bucket), each deal
weighted 1/D (or by `weights`). One iteration:

    P[d, k, h]   = sigma_t[k, h, bucket[d, k]]
    Q, reach, V  = action_values(W, P)                         (core's exact dynamic program)
    r_t(I, a)    = sum over deals d with bucket[d, k] = c of  w_d reach[d,k,h] (Q[d,k,h,a] - v[d,k,h]),
                   v = sigma Q_bet + (1 - sigma) Q_fold
    R(I, a)     += r_t(I, a), then DCFR discounts (Brown & Sandholm 2019, as bombpot/core/solvers/cfr.py:
                   positive x t^a/(t^a+1), negative x t^b/(t^b+1)); CFR+ floors at 0; vanilla CFR none
    sigma_{t+1} = regret matching on R
    S(I)        += omega_t sigma_t(I),  omega_t = t^gamma (DCFR), t (CFR+, linear), 1 (CFR)

Every player acts once, so its own reach of each of its infosets is 1, and the average strategy is
S / sum_t omega_t at every infoset. One player acting once on every path also means the abstraction
keeps perfect recall, so this is ordinary CFR on the abstract game (a Nash equilibrium with two
players; with more, no guarantee, measured by NashConv).

`nash_conv` is exact in the empirical abstract game: for seat k, best-response value
sum_{h,c} max_a sum_{d in c} w_d reach Q(a), minus its value under the profile. With one bucket per hand
and every deal enumerated (small games) it is the true NashConv.
"""
from __future__ import annotations

import time

import torch


def _default_action_values():
    from cucurucho.profile import action_values
    return action_values


def valid_mask(n: int, device=None) -> torch.Tensor:
    """[n, 2^(n-1)] True at the decisions: h < 2^k, except seat n-1 at h = 0 (it wins without acting)."""
    H = 2 ** (n - 1)
    h = torch.arange(H, device=device)
    m = h[None, :] < (2 ** torch.arange(n, device=device))[:, None]
    m[n - 1, 0] = False
    return m


class TabularCFR:
    def __init__(self, n: int, num_buckets: int, scheme: str = "dcfr", alpha: float = 1.5, beta: float = 0.0,
                 gamma: float = 2.0, alternating: bool = True, device="cpu", action_values_fn=None):
        if scheme not in ("dcfr", "cfr+", "linear", "cfr"):
            raise ValueError(scheme)
        self.n, self.K, self.H = n, int(num_buckets), 2 ** (n - 1)
        self.scheme, self.alpha, self.beta, self.gamma = scheme, alpha, beta, gamma
        self.alternating = alternating
        self.device = torch.device(device)
        self.av = action_values_fn or _default_action_values()
        self.valid = valid_mask(n, self.device)
        self.regret = torch.zeros(n, self.H, self.K, 2, dtype=torch.float64, device=self.device)
        self.strat_sum = torch.zeros(n, self.H, self.K, dtype=torch.float64, device=self.device)
        self.weight_sum = 0.0
        self.t = 0
        self.seconds = 0.0
        self.sigma = self._match(self.regret)

    # strategies ------------------------------------------------------------------------------
    def _match(self, regret: torch.Tensor) -> torch.Tensor:
        pos = regret.clamp(min=0)
        tot = pos.sum(-1)
        s = torch.where(tot > 0, pos[..., 1] / tot.clamp(min=1e-300), torch.full_like(tot, 0.5))
        s[self.n - 1, 0] = 1.0
        return s

    def current(self) -> torch.Tensor:
        return self.sigma.float()

    def average(self) -> torch.Tensor:
        if self.weight_sum == 0:
            return self.current()
        s = (self.strat_sum / self.weight_sum).float()
        s[self.n - 1, 0] = 1.0
        return s

    # one pass over a dataset ------------------------------------------------------------------
    def profile(self, sigma: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
        """P [D, n, H] from a strategy table and bucket ids [D, n]."""
        D = buckets.shape[0]
        P = torch.empty(D, self.n, self.H, dtype=torch.float32, device=buckets.device)
        sig = sigma.to(buckets.device, torch.float32)
        for k in range(self.n):
            P[:, k, :] = sig[k][:, buckets[:, k]].T
        return P

    def _chunks(self, D: int, chunk: int):
        for a in range(0, D, chunk):
            yield a, min(D, a + chunk)

    def instant_regrets(self, W, buckets, sigma, weights=None, seats=None, chunk: int = 65536) -> torch.Tensor:
        """r_t [n, H, K, 2] (float64) of `seats` (default all) under `sigma`, summed over the dataset."""
        n, H, K = self.n, self.H, self.K
        D = W.shape[0]
        seats = range(n) if seats is None else seats
        out = torch.zeros(n, H, K, 2, dtype=torch.float64, device=self.device)
        for a, b in self._chunks(D, chunk):
            Wc = W[a:b].to(self.device, torch.float32)
            bc = buckets[a:b].to(self.device)
            P = self.profile(sigma, bc)
            Q, reach, _ = self.av(Wc, P)
            w = (torch.full((b - a,), 1.0 / D, device=self.device) if weights is None
                 else weights[a:b].to(self.device, torch.float32))
            v = P * Q[..., 1] + (1 - P) * Q[..., 0]
            r = (reach * w[:, None, None])[..., None] * (Q - v[..., None])  # [Dc, n, H, 2]
            r = r * self.valid[None, :, :, None]
            for k in seats:
                out[k].index_add_(1, bc[:, k], r[:, k].permute(1, 0, 2).double())
        return out

    def _update(self, k: int, r: torch.Tensor, t: int) -> None:
        R = self.regret[k]
        R += r[k]
        if self.scheme == "cfr+":
            R.clamp_(min=0)
        elif self.scheme == "dcfr":
            pos = t ** self.alpha / (t ** self.alpha + 1.0)
            neg = t ** self.beta / (t ** self.beta + 1.0)
            R.mul_(torch.where(R > 0, torch.full_like(R, pos), torch.full_like(R, neg)))
        self.sigma[k] = self._match(self.regret)[k]

    def iterate(self, W, buckets, weights=None, chunk: int = 65536) -> None:
        start = time.perf_counter()
        self.t += 1
        t = self.t
        omega = {"cfr": 1.0, "cfr+": float(t), "linear": float(t), "dcfr": float(t) ** self.gamma}[self.scheme]
        if self.scheme == "linear":  # linear CFR: iteration t's regrets weighted by t
            scale = float(t)
        else:
            scale = 1.0
        if self.alternating:
            for k in range(self.n):
                r = self.instant_regrets(W, buckets, self.sigma, weights, seats=[k], chunk=chunk)
                self.strat_sum[k] += omega * self.sigma[k]
                self._update(k, r * scale, t)
        else:
            r = self.instant_regrets(W, buckets, self.sigma, weights, chunk=chunk)
            self.strat_sum += omega * self.sigma
            for k in range(self.n):
                self._update(k, r * scale, t)
        self.weight_sum += omega
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.seconds += time.perf_counter() - start

    # evaluation in the abstract game ----------------------------------------------------------
    def nash_conv(self, W, buckets, sigma=None, weights=None, chunk: int = 65536) -> dict:
        """Exact NashConv of `sigma` (default: average) in the empirical abstract game of this dataset."""
        sigma = self.average() if sigma is None else sigma
        n, H, K = self.n, self.H, self.K
        D = W.shape[0]
        J = torch.zeros(n, H, K, 2, dtype=torch.float64, device=self.device)
        value = torch.zeros(n, dtype=torch.float64, device=self.device)
        auto = torch.zeros((), dtype=torch.float64, device=self.device)
        for a, b in self._chunks(D, chunk):
            Wc = W[a:b].to(self.device, torch.float32)
            bc = buckets[a:b].to(self.device)
            P = self.profile(sigma, bc)
            Q, reach, V = self.av(Wc, P)
            w = (torch.full((b - a,), 1.0 / D, device=self.device) if weights is None
                 else weights[a:b].to(self.device, torch.float32))
            value += (V * w[:, None]).sum(0).double()
            j = (reach * w[:, None, None])[..., None] * Q * self.valid[None, :, :, None]
            for k in range(n):
                J[k].index_add_(1, bc[:, k], j[:, k].permute(1, 0, 2).double())
            auto += (w * reach[:, n - 1, 0] * Q[:, n - 1, 0, 1]).sum().double()
        br = J.max(-1).values.sum((1, 2))
        br[n - 1] += auto
        gains = (br - value).clamp(min=0)
        out = {"nash_conv": float(gains.sum()), "gains": gains.tolist(), "values": value.tolist(),
               "br_values": br.tolist()}
        if n == 2:
            out["exploitability"] = out["nash_conv"] / 2
        return out
