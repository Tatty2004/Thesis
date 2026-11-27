# G.4 final grades (value-net solver)

Exact exploitability, in chips per hand (pot 2 chips; ante 1 each, 100 behind), on the three held-out test flop pairs.

- Net: `final_multi_d256L4h8`. Trunk: 300 DCFR iterations. River safe re-solve tolerance: 1e-3 pots. Code: commit `0af4891`.
- All 2,070 turn deals graded per pair. Finished 2026-11-27.

| Test flop pair | Exploitability | Preliminary (sweep d192L4) |
|---|---|---|
| Td5c2s / As9h6c | 0.02722 | 0.0329 |
| AsKh4d / KdQdTd | 0.02673 | 0.0336 |
| KhJd9c / 7h4c2c | 0.03061 | 0.0388 |
| **Mean** | **0.0282** | 0.0351 |

`grade_*.json` holds the grader's output. `trunk_*.json` holds the trunk solve's arguments and its per-checkpoint flop+turn exploitability against the net's own leaf values. About 285 GPU-hours of river re-solves per pair.
