"""Grade a saved policy on an exact gate game.

    python -m cucurucho.exact.gate --game small_hu --policy DIR      exploitability (antes/hand), exact
    python -m cucurucho.exact.gate --game pools3 --policy DIR        NashConv and per-seat gains, exact
    --policy builtin:solve   grades the game's own solver output (LP for small_hu, DCFR for pools3)
Prints one JSON object, with the game's baselines for scale.
"""
from __future__ import annotations

import argparse
import json


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=["small_hu", "pools3"], required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--hands-per-pool", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3000, help="DCFR iterations for pools3 builtin:solve")
    a = ap.parse_args(argv)
    if a.game == "small_hu":
        from .small_hu import SmallDeckHU
        g = SmallDeckHU()
        pol = g.solve()[0] if a.policy == "builtin:solve" else _load(a.policy)
        ev = g.evaluate(pol)
        out = {"game": "small_hu", "policy": a.policy, "exploitability": ev["exploitability"],
               "value0": ev["value0"], "game_value0": g.solve()[1], "baselines": g.baselines()}
    else:
        from .pools3 import Pools3
        g = Pools3(hands_per_pool=a.hands_per_pool, seed=a.seed)
        pol = g.solve(a.iters)[0] if a.policy == "builtin:solve" else _load(a.policy)
        nc, gains = g.nash_conv(pol)
        out = {"game": "pools3", "policy": a.policy, "hands_per_pool": a.hands_per_pool, "seed": a.seed,
               "nash_conv": nc, "gains": gains, "baselines": g.baselines()}
    print(json.dumps(out, indent=1))
    return out


def _load(d):
    from cucurucho.policy import load_policy
    return load_policy(d)


if __name__ == "__main__":
    main()
