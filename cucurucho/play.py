"""Query a Cucurucho model on any spot.

    python -m cucurucho.play --model DIR --n 6 --seat 3 --before BF --hand AhKh7c7d2s --flops QhJh4c/9s8s2d
    python -m cucurucho.play --model builtin:flop_made --n 2 --seat 1 --hand ... --flops ... --all-histories

Seats are numbered 1..n in action order on the command line (seat 1 acts first); `--before` lists the
earlier seats' actions in order, B = bet, F = fold (so it has seat - 1 letters). Prints the model's
P(bet) and Monte Carlo EV(bet), EV(fold) in antes, against the same model in every other seat: the other
hands are drawn uniformly from the unseen cards, weighted by how likely the earlier seats were to act
as given with them (a ratio estimate, with its standard error), runouts sampled.
"""
from __future__ import annotations

import argparse
import math
import sys

import torch


def _hist_string(h: int, k: int) -> str:
    return "".join("B" if (h >> j) & 1 else "F" for j in range(k)) or "-"


@torch.no_grad()
def query(policy, n: int, seat0: int, hand, flops, M: int = 4096, R: int = 16, seed: int = 0, device=None,
          histories=None) -> list[dict]:
    """Rows for the given histories (default: all 2^seat0) at 0-based seat `seat0`."""
    from cucurucho.policy import profile_tensor
    from cucurucho.profile import action_values
    from cucurucho.rules import deal_tables

    from cucurucho.evaluate.games import default_device
    from cucurucho.evaluate.sampling import sample_others
    dev = default_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    hero = torch.as_tensor(hand, dtype=torch.long, device=dev).view(1, 5).sort(-1).values
    fl = torch.as_tensor(flops, dtype=torch.long, device=dev).view(1, 2, 3)
    used = torch.cat([hero.flatten(), fl.flatten()])
    if used.unique().numel() != 11:
        raise SystemExit("the hand and the flops share a card")
    holes = sample_others(hero, fl, n, seat0, M, gen)[0]  # [M, n, 5]
    ff = fl.expand(M, 2, 3)
    W = deal_tables(holes, ff, None, R=R, gen=gen)
    P = profile_tensor(policy, holes, ff, n).to(W.device)
    Q, reach, _ = action_values(W, P)
    Hk = 2 ** seat0
    rows = []
    for h in (range(Hk) if histories is None else histories):
        r = reach[:, seat0, h].double()
        row = {"history": _hist_string(h, seat0), "h": h, "p_history": float(r.mean()),
               "p_bet": float(P[0, seat0, h])}
        if seat0 == n - 1 and h == 0:
            row.update(no_decision=True, ev_bet=float(n - 1), ev_fold=float("nan"))
            rows.append(row)
            continue
        s = r.sum()
        for a, key in ((1, "ev_bet"), (0, "ev_fold")):
            q = Q[:, seat0, h, a].double()
            if s <= 0:
                row[key], row[key + "_se"] = float("nan"), float("nan")
                continue
            ev = float((r * q).sum() / s)
            se = float(torch.sqrt(((r * (q - ev)) ** 2).sum()) / s)
            row[key], row[key + "_se"] = ev, se
        row["no_decision"] = False
        rows.append(row)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--model", required=True, help="policy dir, or builtin:always_bet|random|flop_made|flop_made3|threshold")
    ap.add_argument("--n", type=int, required=True, help="players at the table, 2..6")
    ap.add_argument("--seat", type=int, required=True, help="your seat, 1..n (1 acts first)")
    ap.add_argument("--before", default="", help="earlier seats' actions in order, e.g. BF (B bet, F fold)")
    ap.add_argument("--hand", required=True, help="five hole cards, e.g. AhKh7c7d2s")
    ap.add_argument("--flops", required=True, help="flop A / flop B, e.g. QhJh4c/9s8s2d")
    ap.add_argument("--all-histories", action="store_true", help="table over every possible earlier-action history")
    ap.add_argument("--samples", type=int, default=4096, help="opponent hand sets (default 4096)")
    ap.add_argument("--runouts", type=int, default=16, help="runouts per sample (default 16)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    from cucurucho.cards import parse_cards, parse_flops

    from cucurucho.evaluate.baselines import resolve_policy
    if not 2 <= a.n <= 6:
        raise SystemExit("--n must be 2..6")
    if not 1 <= a.seat <= a.n:
        raise SystemExit("--seat must be 1..n")
    seat0 = a.seat - 1
    before = a.before.strip().upper()
    if not a.all_histories:
        if len(before) != seat0 or set(before) - {"B", "F"}:
            raise SystemExit(f"--before needs {seat0} letters of B/F for seat {a.seat}")
    hist = None if a.all_histories else [sum(1 << j for j, c in enumerate(before) if c == "B")]
    hand = parse_cards(a.hand)
    flops = parse_flops(a.flops)
    if len(hand) != 5:
        raise SystemExit("--hand needs exactly 5 cards")
    pol = resolve_policy(a.model)
    rows = query(pol, a.n, seat0, hand, flops, M=a.samples, R=a.runouts, seed=a.seed, device=a.device, histories=hist)
    print(f"model {getattr(pol, 'name', a.model)}; {a.n} players, seat {a.seat}; hand {a.hand}; flops {a.flops}; "
          f"ante 1, bet {a.n}; {a.samples} samples x {a.runouts} runouts")
    print(f"{'before':>8} {'P(before)':>9} {'P(bet)':>7} {'EV(bet)':>16} {'EV(fold)':>9} {'best':>5}")
    for r in rows:
        if r.get("no_decision"):
            print(f"{r['history']:>8} {r['p_history']:9.4f} {'-':>7} {'wins pot, +' + str(a.n - 1):>16} {'-':>9} {'-':>5}")
            continue
        evb = "n/a" if math.isnan(r["ev_bet"]) else f"{r['ev_bet']:+.3f} ±{r['ev_bet_se']:.3f}"
        best = "-" if math.isnan(r["ev_bet"]) else ("bet" if r["ev_bet"] > r["ev_fold"] else "fold")
        print(f"{r['history']:>8} {r['p_history']:9.4f} {r['p_bet']:7.3f} {evb:>16} {r['ev_fold']:+9.3f} {best:>5}")
    if any(r["p_history"] == 0 for r in rows if not r.get("no_decision")):
        print("n/a: the model never produces that history with any sampled hands", file=sys.stderr)


if __name__ == "__main__":
    main()
