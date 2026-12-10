"""Decision slots, context tables, per-seat training records and reservoir buffers for one table size n.

A *slot* is (seat k, history h) with h < 2^k (DESIGN.md "Histories"); (n-1, 0) is the no-contest slot (no
decision). Tensors over slots are [B, n, H] with H = 2^(n-1), like the policy tensor P.

A *record* is one (deal, seat): the seat's 11 cards (hole, flop A, flop B), the seat index k, and per-history
targets y [H, Dy] and weights w [H] (weight 0 = not trained: invalid slot or zero reach). One card vector per
record serves all of its histories, which is what makes training cheap."""
from __future__ import annotations

import torch


def valid_slots(n: int) -> torch.Tensor:
    H = 2 ** (n - 1)
    v = torch.zeros(n, H, dtype=torch.bool)
    for k in range(n):
        v[k, : 2 ** k] = True
    v[n - 1, 0] = False
    return v


class Layout:
    """Slots and the context table ctx[k, h] for one n. The context is read from core's `encode` with dummy
    cards; it depends only on (n, k, h), which tests check."""

    def __init__(self, n: int, device: str | torch.device = "cpu"):
        from cucurucho.encode import encode

        self.n, self.H = n, 2 ** (n - 1)
        self.device = torch.device(device)
        self.valid = valid_slots(n).to(self.device)
        self.pairs = self.valid.nonzero()  # [npairs, 2]: (k, h) with a decision
        holes = torch.tensor([[0, 5, 10, 15, 20]], dtype=torch.long)
        flops = torch.tensor([[[25, 30, 35], [40, 45, 50]]], dtype=torch.long)
        rows = []
        for k in range(n):
            for h in range(self.H):
                hh = min(h, 2 ** k - 1)  # slots past 2^k are never used; any valid context fills them
                _, _, ctx = encode(holes, flops, n, k, hh)
                rows.append(torch.as_tensor(ctx, dtype=torch.float32).reshape(-1))
        self.ctx = torch.stack(rows).view(n, self.H, -1).to(self.device)
        self.ctx_dim = self.ctx.shape[-1]

    def deal_cards(self, holes: torch.Tensor, flops: torch.Tensor) -> torch.Tensor:
        """holes [B, n, 5], flops [B, 2, 3] -> cards [B*n, 11] (record order: deal-major, seat-minor)."""
        B, n = holes.shape[:2]
        f = flops.reshape(B, 1, 6).expand(B, n, 6)
        return torch.cat([holes, f], -1).reshape(B * n, 11).long()


def slot_outputs(net, cards: torch.Tensor, layout: Layout, extra: torch.Tensor | None = None,
                 chunk: int = 2048) -> torch.Tensor:
    """Net outputs at every slot of every record: cards [M, 11] (M = B*n records, seat = index % n),
    extra [M, E] or None -> [M, H, out]. Each record's card vector is computed once."""
    n, H = layout.n, layout.H
    M = cards.shape[0]
    k_of = torch.arange(M, device=cards.device) % n
    outs = []
    for s in range(0, M, chunk):
        c = cards[s:s + chunk]
        cv = net.card_vector(c)
        ctx = layout.ctx[k_of[s:s + chunk]]  # [m, H, C]
        e = None if extra is None else extra[s:s + chunk, None, :]
        outs.append(net.head_out(cv[:, None, :], ctx, e).float())
    return torch.cat(outs)


def record_outputs(net, cards: torch.Tensor, k: torch.Tensor, layout: Layout,
                   extra: torch.Tensor | None = None) -> torch.Tensor:
    """Training forward: cards [m, 11], seat k [m] -> [m, H, out] (with grad)."""
    cv = net.card_vector(cards)
    ctx = layout.ctx[k.long()]
    e = None if extra is None else extra[:, None, :]
    return net.head_out(cv[:, None, :], ctx, e)


class Reservoir:
    """Fixed-capacity reservoir of records on one device (uniform over every record ever added).

    Fields: cards uint8 [C, 11], k uint8 [C], y [C, H, Dy] (float16 by default), w float32 [C, H],
    optionally extra float16 [C, E]."""

    def __init__(self, capacity: int, H: int, Dy: int, device, extra_dim: int = 0, y_dtype=torch.float16):
        self.cap, self.count, self.size = capacity, 0, 0
        dev = torch.device(device)
        self.cards = torch.zeros(capacity, 11, dtype=torch.uint8, device=dev)
        self.k = torch.zeros(capacity, dtype=torch.uint8, device=dev)
        self.y = torch.zeros(capacity, H, Dy, dtype=y_dtype, device=dev)
        self.w = torch.zeros(capacity, H, dtype=torch.float32, device=dev)
        self.extra = torch.zeros(capacity, extra_dim, dtype=torch.float16, device=dev) if extra_dim else None

    def add(self, cards, k, y, w, extra=None, gen: torch.Generator | None = None) -> None:
        m = cards.shape[0]
        dev = self.cards.device
        idx = torch.arange(self.count, self.count + m, device=dev)
        # reservoir sampling: record number c (0-based) goes to slot c while there is room, else to a uniform
        # slot in [0, c] if that slot is < capacity
        j = torch.floor(torch.rand(m, generator=gen, device=dev) * (idx + 1).float()).long()
        slot = torch.where(idx < self.cap, idx, j)
        keep = slot < self.cap
        slot = slot[keep]
        self.cards[slot] = cards[keep].to(torch.uint8)
        self.k[slot] = k[keep].to(torch.uint8)
        self.y[slot] = y[keep].to(self.y.dtype)
        self.w[slot] = w[keep].float()
        if self.extra is not None:
            self.extra[slot] = extra[keep].to(self.extra.dtype)
        self.count += m
        self.size = min(self.cap, self.count)

    def sample(self, m: int, gen: torch.Generator | None = None):
        i = torch.randint(0, self.size, (m,), generator=gen, device=self.cards.device)
        e = None if self.extra is None else self.extra[i].float()
        return self.cards[i].long(), self.k[i].long(), self.y[i].float(), self.w[i], e
