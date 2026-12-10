"""NetPolicy: a trained CardSetNet as a `Policy` (DESIGN.md "Core API", policy.py protocol).

prob_bet(holes [B,5], flops [B,2,3], n, seat, h) encodes each infoset with core's `encode`, runs the net and
returns P(bet) in [0, 1] ("logit" nets: sigmoid of the output; "regret" nets: regret matching on the two
outputs). The no-contest slot (seat n-1, h 0) always returns 1.

On disk: policy.json {"kind": "cucurucho.selfplay.policy_net:NetPolicy", "args": {...}} and weights.pt
{"cfg": CardSetNet kwargs, "state": state_dict}."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from cucurucho.selfplay.algos import regret_matching
from cucurucho.selfplay.nets import CardSetNet

KIND = "cucurucho.selfplay.policy_net:NetPolicy"


def _feature_fn(name: str | None):
    if not name:
        return None
    if name == "equity":
        from cucurucho.features import equity_features  # model B (owner: buckets)

        def fn(holes, flops, n):
            return equity_features(holes, flops, n, None)
        return fn
    raise ValueError(f"unknown features {name!r}")


class NetPolicy:
    def __init__(self, net: CardSetNet, name: str = "net", out: str = "logit", features: str | None = None,
                 meta: dict | None = None, device=None):
        self.net = net.eval()
        self.name = name
        self.out = out
        self.features = features
        self._feat = _feature_fn(features)
        self.meta = dict(meta or {})
        self.device = torch.device(device) if device is not None else next(net.parameters()).device
        self.net.to(self.device)

    @torch.no_grad()
    def prob_bet(self, holes, flops, n, seat, h, chunk: int = 8192) -> torch.Tensor:
        from cucurucho.encode import encode

        dev = self.device
        holes = torch.as_tensor(holes, device=dev).long().reshape(-1, 5)
        flops = torch.as_tensor(flops, device=dev).long().reshape(-1, 2, 3)
        B = holes.shape[0]
        cards, _, ctx = encode(holes, flops, n, seat, h)
        cards = torch.as_tensor(cards, device=dev).long()
        ctx = torch.as_tensor(ctx, device=dev).float()
        extra = None
        if self._feat is not None:
            n_rows = torch.as_tensor(n, device=dev).long().expand(B)
            extra = torch.empty(B, 0, device=dev)
            parts = []
            for nv in torch.unique(n_rows).tolist():  # features depend on the table size
                m = n_rows == nv
                parts.append((m, torch.as_tensor(self._feat(holes[m], flops[m], int(nv)), device=dev).float()))
            extra = torch.zeros(B, parts[0][1].shape[1], device=dev)
            for m, f in parts:
                extra[m] = f
        outs = []
        for s in range(0, B, chunk):
            cv = self.net.card_vector(cards[s:s + chunk])
            e = None if extra is None else extra[s:s + chunk]
            outs.append(self.net.head_out(cv, ctx[s:s + chunk], e).float())
        o = torch.cat(outs) if outs else torch.zeros(0, self.net.cfg["out_dim"], device=dev)
        p = torch.sigmoid(o[:, 0]) if self.out == "logit" else regret_matching(o)
        n_t = torch.as_tensor(n, device=dev).long().expand(B)
        s_t = torch.as_tensor(seat, device=dev).long().expand(B)
        h_t = torch.as_tensor(h, device=dev).long().expand(B)
        return torch.where((s_t == n_t - 1) & (h_t == 0), torch.ones_like(p), p).float()

    # ---- persistence ----------------------------------------------------------------------------------------
    def args(self) -> dict:
        return {"name": self.name, "out": self.out, "features": self.features, "meta": self.meta}

    def save(self, d) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        torch.save({"cfg": self.net.cfg, "state": sd}, d / "weights.pt")
        (d / "policy.json").write_text(json.dumps({"kind": KIND, "args": self.args()}, indent=1) + "\n")

    @classmethod
    def load(cls, d, device=None, **override) -> "NetPolicy":
        d = Path(d)
        spec = json.loads((d / "policy.json").read_text())
        blob = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
        net = CardSetNet(**blob["cfg"])
        net.load_state_dict(blob["state"])
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        args = dict(spec["args"])
        args.update(override)
        return cls(net, device=device, **args)
