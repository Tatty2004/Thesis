"""CardSetNet: the card-reading network shared by every self-play model (DESIGN.md).

Each of the 11 cards (5 hole, flop A, flop B) is a token: rank embedding + suit embedding + role embedding
(0 hole, 1 flop A, 2 flop B). A transformer encoder without positions reads the set; the hole, flop-A and
flop-B tokens are mean-pooled into one card vector per (hand, flops). That vector is computed once and reused
for every history of a seat: the head is an MLP on [card vector, extra features, context].

`augment` applies the game's symmetries to card tensors: a random permutation of the deck's suits and a random
swap of the two boards. Values and strategies are invariant under both, so targets stay valid."""
from __future__ import annotations

import torch
import torch.nn as nn

ROLES = torch.tensor([0] * 5 + [1] * 3 + [2] * 3, dtype=torch.long)
SWAP = torch.tensor([0, 1, 2, 3, 4, 8, 9, 10, 5, 6, 7], dtype=torch.long)


class CardSetNet(nn.Module):
    def __init__(self, ctx_dim: int, out_dim: int = 1, d: int = 128, layers: int = 3, heads: int = 4,
                 ff: int = 4, head_width: int = 256, head_layers: int = 2, extra_dim: int = 0):
        super().__init__()
        self.cfg = dict(ctx_dim=ctx_dim, out_dim=out_dim, d=d, layers=layers, heads=heads, ff=ff,
                        head_width=head_width, head_layers=head_layers, extra_dim=extra_dim)
        self.rank = nn.Embedding(13, d)
        self.suit = nn.Embedding(4, d)
        self.role = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.card_dim = 3 * d
        w = self.card_dim + extra_dim + ctx_dim
        mlp: list[nn.Module] = []
        for _ in range(head_layers):
            mlp += [nn.Linear(w, head_width), nn.GELU()]
            w = head_width
        last = nn.Linear(w, out_dim)
        nn.init.zeros_(last.weight)  # start at output 0: uniform policy (logit 0) / zero regrets
        nn.init.zeros_(last.bias)
        mlp.append(last)
        self.head = nn.Sequential(*mlp)

    def card_vector(self, cards: torch.Tensor) -> torch.Tensor:
        """cards [M, 11] long -> [M, 3d]."""
        cards = cards.long()
        roles = ROLES.to(cards.device)
        x = self.rank(torch.div(cards, 4, rounding_mode="floor")) + self.suit(cards % 4) + self.role(roles)[None]
        x = self.norm(self.enc(x))
        return torch.cat([x[:, :5].mean(1), x[:, 5:8].mean(1), x[:, 8:11].mean(1)], -1)

    def head_out(self, cv: torch.Tensor, ctx: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        """cv [..., 3d], ctx [..., C], extra [..., E] (broadcast) -> [..., out_dim]."""
        parts = [cv] if extra is None else [cv, extra]
        shape = torch.broadcast_shapes(cv.shape[:-1], ctx.shape[:-1])
        parts = [p.expand(*shape, p.shape[-1]) for p in parts] + [ctx.expand(*shape, ctx.shape[-1])]
        return self.head(torch.cat(parts, -1))


def augment(cards: torch.Tensor, gen: torch.Generator | None, suits=(0, 1, 2, 3), swap: bool = True) -> torch.Tensor:
    """Random permutation of `suits` (the deck's suits) per row and a random board swap. cards [M, 11]."""
    M = cards.shape[0]
    dev = cards.device
    cards = cards.long()
    if len(suits) > 1:
        s_t = torch.tensor(list(suits), dtype=torch.long, device=dev)
        perm = torch.argsort(torch.rand(M, len(suits), generator=gen, device=dev), dim=1)
        lut = torch.arange(4, device=dev).repeat(M, 1)
        lut[:, s_t] = s_t[perm]
        cards = torch.div(cards, 4, rounding_mode="floor") * 4 + torch.gather(lut, 1, cards % 4)
    if swap:
        m = torch.rand(M, generator=gen, device=dev) < 0.5
        cards = torch.where(m[:, None], cards[:, SWAP.to(dev)], cards)
    return cards
