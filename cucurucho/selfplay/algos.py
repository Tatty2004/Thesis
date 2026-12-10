"""The self-play update rules (DESIGN.md "Self-play"; PLAN.md section 3).

Notation, per deal b, seat k, history h (a slot), with P the profile that generated the values:
  Q[b,k,h,a]  exact value to seat k of action a (0 fold, 1 bet) given h was reached, later seats following P
              (cucurucho.profile.action_values), and reach[b,k,h] the earlier seats' probability of h.
  d = (Q[...,1] - Q[...,0]) / n       the bet-minus-fold advantage, in starting pots (pot0 = n antes).
Each player acts once, so a player's own reach to any of its infosets is 1. Conditional infoset values are the
reach-weighted means of the per-deal values (the posterior over the others' hands is prior x reach), which is
what a regression with weight `reach` estimates.

A2 MMD (magnetic mirror descent, Sokota et al. 2023), uniform magnet, logit z = log(p / (1 - p)):
      z_{t+1}(I) = (z_t(I) + eta * d_t(I)) / (1 + eta * alpha_t)
  regressed (weighted MSE, weight reach) onto the current net; alpha_t decays geometrically from alpha0 to
  alpha_min (the fixed point at fixed alpha is the logit QRE p = sigmoid(d / alpha)). Last iterate exported.
A3 FP (fictitious play with a learned best response): a critic A(I) ~ E[d | I] under the average profile
  (weighted MSE, weight reach, warm-started every iteration); best response b_t(I) = sigmoid(A(I) / tau) (hard
  step if tau = 0); the average net is trained (BCE) on a reservoir of (I, b_t) with weight 1 ("uniform": classic
  FP, step 1/t) or t ("linear": step 2/(t+1)).
A1 SD-CFR (Deep CFR / single deep CFR with exact action values, linear CFR): instantaneous regrets
      r_t(I, bet) = (1 - p_t(I)) d_t,   r_t(I, fold) = - p_t(I) d_t
  go to a regret reservoir with weight t * reach (linear CFR, counterfactual reach); the regret net (weighted MSE
  on the reservoir) gives sigma_{t+1} = regret matching (argmax when no positive regret; uniform at t = 1). The
  average strategy is sum_t t sigma_t / sum_t t per infoset (own reach 1); it is distilled from a strategy
  reservoir of (I, sigma_t) with weight t into the exported average net."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from cucurucho.selfplay.layout import Layout, Reservoir, record_outputs, slot_outputs
from cucurucho.selfplay.nets import CardSetNet, augment


def regret_matching(R: torch.Tensor) -> torch.Tensor:
    """R [..., 2] = (regret of bet, regret of fold) -> probability of bet."""
    pos = R.clamp_min(0)
    s = pos.sum(-1)
    return torch.where(s > 0, pos[..., 0] / s.clamp_min(1e-30), (R[..., 0] > R[..., 1]).to(R.dtype))


class Algo:
    """Shared machinery: nets, optimizers, AMP, record building and weighted regression."""

    name = "base"

    def __init__(self, cfg: dict, layout: Layout, device, extra_dim: int = 0, gen: torch.Generator | None = None):
        self.cfg = cfg
        self.acfg = cfg.get("algo", {})
        self.tcfg = cfg.get("train", {})
        self.layout = layout
        self.device = torch.device(device)
        self.n, self.H = layout.n, layout.H
        self.pot0 = float(layout.n)
        self.extra_dim = extra_dim
        self.gen = gen
        self.amp = bool(self.tcfg.get("amp", True)) and self.device.type == "cuda"
        self.lr = float(self.tcfg.get("lr", 3e-4))
        self.mb = int(self.tcfg.get("minibatch", 1024))
        self.clip = float(self.tcfg.get("clip", 1.0))
        aug = self.tcfg.get("augment", True)
        self.aug_suits = tuple(self.tcfg.get("aug_suits", [0, 1, 2, 3]))
        self.aug_swap = bool(self.tcfg.get("aug_swap", True)) and bool(aug)
        self.aug_on = bool(aug)
        self.nets: dict[str, CardSetNet] = {}
        self.opts: dict[str, torch.optim.Optimizer] = {}
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self._k = None

    # ---- nets -----------------------------------------------------------------------------------------
    def add_net(self, key: str, out_dim: int) -> CardSetNet:
        ncfg = dict(self.cfg.get("net", {}))
        net = CardSetNet(ctx_dim=self.layout.ctx_dim, out_dim=out_dim, extra_dim=self.extra_dim, **ncfg).to(self.device)
        self.nets[key] = net
        self.opts[key] = torch.optim.Adam(net.parameters(), lr=self.lr)
        return net

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.amp)

    @torch.no_grad()
    def outputs(self, key: str, cards: torch.Tensor, extra=None) -> torch.Tensor:
        net = self.nets[key]
        net.eval()
        with self.autocast():
            out = slot_outputs(net, cards, self.layout, extra, chunk=int(self.tcfg.get("eval_chunk", 4096)))
        net.train()
        return out.float()

    def seat_index(self, M: int) -> torch.Tensor:
        return torch.arange(M, device=self.device) % self.n

    def valid_w(self, M: int) -> torch.Tensor:
        return self.layout.valid[self.seat_index(M)].float()  # [M, H]

    # ---- weighted regression ----------------------------------------------------------------------------
    def fit(self, key: str, draw, steps: int, loss: str) -> float:
        """`draw()` -> (cards [m,11], k [m], y [m,H,Dy], w [m,H], extra or None). Returns the mean loss."""
        net, opt = self.nets[key], self.opts[key]
        tot = 0.0
        for _ in range(steps):
            cards, k, y, w, extra = draw()
            if self.aug_on:
                cards = augment(cards, self.gen, self.aug_suits, self.aug_swap)
            with self.autocast():
                out = record_outputs(net, cards, k, self.layout, extra)
            out = out.float()
            if loss == "mse":
                per = ((out - y) ** 2).sum(-1)
            elif loss == "bce":
                per = F.binary_cross_entropy_with_logits(out[..., 0], y[..., 0], reduction="none")
            else:
                raise ValueError(loss)
            ws = w.sum()
            if float(ws) <= 0:
                continue
            l = (per * w).sum() / ws
            opt.zero_grad(set_to_none=True)
            self.scaler.scale(l).backward()
            self.scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), self.clip)
            self.scaler.step(opt)
            self.scaler.update()
            tot += float(l)
        return tot / max(steps, 1)

    def fresh_draw(self, cards, y, w, extra=None):
        """Minibatches without replacement from one iteration's records (reshuffled when exhausted)."""
        M = cards.shape[0]
        k = self.seat_index(M)
        state = {"perm": torch.randperm(M, device=self.device, generator=self.gen), "pos": 0}

        def draw():
            if state["pos"] + self.mb > M:
                state["perm"] = torch.randperm(M, device=self.device, generator=self.gen)
                state["pos"] = 0
            i = state["perm"][state["pos"]: state["pos"] + self.mb]
            state["pos"] += self.mb
            return cards[i], k[i], y[i], w[i], (None if extra is None else extra[i])

        return draw

    def reservoir_draw(self, res: Reservoir):
        def draw():
            return res.sample(self.mb, self.gen)
        return draw

    # ---- interface ----------------------------------------------------------------------------------------
    def acting_P(self, cards: torch.Tensor, B: int, t: int, extra=None) -> torch.Tensor:
        raise NotImplementedError

    def update(self, cards, P, Q, reach, t: int, extra=None) -> dict:
        raise NotImplementedError

    def export_key(self) -> str:
        raise NotImplementedError

    def to_P(self, p_rec: torch.Tensor, B: int) -> torch.Tensor:
        """[B*n, H] record-major probabilities -> P [B, n, H] with the no-contest slot forced to bet."""
        P = p_rec.view(B, self.n, self.H).clone()
        P[:, self.n - 1, 0] = 1.0
        return P

    def advantage(self, Q: torch.Tensor) -> torch.Tensor:
        """Q [B, n, H, 2] -> d [B*n, H] in starting pots."""
        return ((Q[..., 1] - Q[..., 0]) / self.pot0).reshape(-1, self.H)

    def state_dict(self) -> dict:
        return {"nets": {k: v.state_dict() for k, v in self.nets.items()},
                "opts": {k: v.state_dict() for k, v in self.opts.items()}}

    def load_state_dict(self, sd: dict) -> None:
        for k, v in sd["nets"].items():
            self.nets[k].load_state_dict(v)
        for k, v in sd.get("opts", {}).items():
            self.opts[k].load_state_dict(v)


class MMD(Algo):
    name = "mmd"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.add_net("pol", 1)
        c = self.acfg
        self.eta = float(c.get("eta", 1.0))
        self.alpha0 = float(c.get("alpha0", 1.0))
        self.alpha_min = float(c.get("alpha_min", 0.005))
        self.decay = float(c.get("alpha_decay_iters", 2000))
        self.zmax = float(c.get("zmax", 12.0))
        self.steps = int(c.get("steps_per_iter", 4))
        self._z = None

    def alpha(self, t: int) -> float:
        f = min(1.0, t / max(self.decay, 1.0))
        return max(self.alpha_min, self.alpha0 * (self.alpha_min / self.alpha0) ** f)

    def acting_P(self, cards, B, t, extra=None):
        self._z = self.outputs("pol", cards, extra)[..., 0]
        return self.to_P(torch.sigmoid(self._z), B)

    def update(self, cards, P, Q, reach, t, extra=None):
        d = self.advantage(Q)
        a = self.alpha(t)
        target = ((self._z + self.eta * d) / (1.0 + self.eta * a)).clamp(-self.zmax, self.zmax)
        w = reach.reshape(-1, self.H) * self.valid_w(cards.shape[0])
        loss = self.fit("pol", self.fresh_draw(cards, target[..., None], w, extra), self.steps, "mse")
        return {"loss": loss, "alpha": a}

    def export_key(self):
        return "pol"


class FP(Algo):
    name = "fp"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.add_net("avg", 1)
        self.add_net("critic", 1)
        c = self.acfg
        self.tau = float(c.get("tau", 0.0))
        self.weighting = c.get("avg_weight", "linear")
        self.steps_c = int(c.get("critic_steps", 8))
        self.steps_a = int(c.get("avg_steps", 8))
        self.res = Reservoir(int(c.get("reservoir", 2_000_000)), self.H, 1, self.device, self.extra_dim)

    def acting_P(self, cards, B, t, extra=None):
        z = self.outputs("avg", cards, extra)[..., 0]
        return self.to_P(torch.sigmoid(z), B)

    def update(self, cards, P, Q, reach, t, extra=None):
        M = cards.shape[0]
        d = self.advantage(Q)
        valid = self.valid_w(M)
        w = reach.reshape(-1, self.H) * valid
        lc = self.fit("critic", self.fresh_draw(cards, d[..., None], w, extra), self.steps_c, "mse")
        A = self.outputs("critic", cards, extra)[..., 0]
        b = torch.sigmoid(A / self.tau) if self.tau > 0 else (A > 0).float()
        wt = float(t) if self.weighting == "linear" else 1.0
        self.res.add(cards, self.seat_index(M), b[..., None], valid * wt, extra, self.gen)
        la = self.fit("avg", self.reservoir_draw(self.res), self.steps_a, "bce")
        return {"loss": la, "critic_loss": lc, "br_bet_rate": float((b * w).sum() / w.sum().clamp_min(1e-12))}

    def export_key(self):
        return "avg"


class SDCFR(Algo):
    name = "sdcfr"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.add_net("reg", 2)
        self.add_net("avg", 1)
        c = self.acfg
        self.steps_r = int(c.get("regret_steps", 16))
        self.steps_a = int(c.get("avg_steps", 8))
        self.reinit_every = int(c.get("reinit_every", 0))  # retrain the regret net from scratch every k iterations
        self.reinit_steps = int(c.get("reinit_steps", 2000))
        self.rres = Reservoir(int(c.get("reservoir", 2_000_000)), self.H, 2, self.device, self.extra_dim)
        self.sres = Reservoir(int(c.get("strategy_reservoir", 2_000_000)), self.H, 1, self.device, self.extra_dim)

    def acting_P(self, cards, B, t, extra=None):
        if t <= 1:
            p = torch.full((cards.shape[0], self.H), 0.5, device=self.device)
        else:
            p = regret_matching(self.outputs("reg", cards, extra))
        return self.to_P(p, B)

    def update(self, cards, P, Q, reach, t, extra=None):
        M = cards.shape[0]
        d = self.advantage(Q)
        p = P.reshape(-1, self.H)
        valid = self.valid_w(M)
        k = self.seat_index(M)
        y = torch.stack([(1 - p) * d, -p * d], -1)
        self.rres.add(cards, k, y, reach.reshape(-1, self.H) * valid * float(t), extra, self.gen)
        steps = self.steps_r
        if self.reinit_every and t % self.reinit_every == 0:
            ncfg = dict(self.cfg.get("net", {}))
            self.nets["reg"] = CardSetNet(ctx_dim=self.layout.ctx_dim, out_dim=2, extra_dim=self.extra_dim,
                                          **ncfg).to(self.device)
            self.opts["reg"] = torch.optim.Adam(self.nets["reg"].parameters(), lr=self.lr)
            steps = self.reinit_steps
        lr_ = self.fit("reg", self.reservoir_draw(self.rres), steps, "mse")
        self.sres.add(cards, k, p[..., None], valid * float(t), extra, self.gen)
        la = self.fit("avg", self.reservoir_draw(self.sres), self.steps_a, "bce")
        return {"loss": la, "regret_loss": lr_}

    def export_key(self):
        return "avg"


ALGOS = {"mmd": MMD, "fp": FP, "sdcfr": SDCFR}
