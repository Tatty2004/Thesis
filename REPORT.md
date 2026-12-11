# Progress report: September – December 2026

Heads-up double-board bomb-pot solver (Princeton COS senior thesis). This file collects the most
important results from the start of the project (2026-09-28) to 2026-12-10: what was built, every
model that was trained and why, and the numbers. The longer write-up with derivations is
`docs/summary/summary.pdf`.

**Units.** Exploitability is NashConv / 2 in **chips per hand**, measured exactly (not estimated)
unless marked. Every game starts with a 2-chip pot (ante 1 each). Network errors are the
range-weighted **hand MAE in pots** on held-out data.

**Headline.** The value-network solver (exact flop+turn trunk, a learned turn-end value network,
safe river re-solving) reaches **0.0247 chips/hand** (1.2% of the starting pot) on three held-out
flop pairs of real no-limit double-board Hold'em, graded exactly.

---

## 1. The game and the approach

- **Double-board bomb pot:** both players ante, there is no preflop betting, and two boards are dealt.
  Each board pays half the pot. The thesis target is PLO; all the work so far uses **Hold'em hands on a
  52-card deck** as the proxy (1,035 hands per player per flop pair, against 163,185 for PLO).
- **The game splits by flop pair.** Because nobody acts before the flop, the game is a weighted average of
  independent flop-pair games: 9,273,888 distinct pairs once suit relabelings and board swaps are removed.
  One flop pair has 2,070 turn deals and 3.9 M runouts.
- **Two betting structures:**
  - *Limit* (toy games and M1): bets of 2/4/4, at most one bet and one raise per street.
  - *No-limit* (the value-network solver): 100 behind, bets and raises of ½ pot or pot,
    at most 2 aggressive actions per street. That gives 169 lines into the river, 349,830
    turn-end leaves per flop pair, and a 24 GB flop+turn solver state.
- **Thesis idea: joint equity bucketing.** Bucket hands on the pair of equities (board A, board B)
  instead of their average.

## 2. Timeline

| Date | Milestone |
|---|---|
| 09-28 – 09-29 | Core solvers (CFR/CFR+/DCFR, LP, best response); Kuhn, Leduc, Board-Leduc; toy bucketing experiment |
| 10-06 | Hold'em layer R1–R5: evaluator, range solver with card removal, first real-deck exact solve, sampled river solver |
| 10-27 – 11-03 | **M1**: two 71-hour real-deck limit solves comparing river abstractions |
| 11-09 | Pivot to the **value-network solver** (DeepStack-style) on the no-limit game |
| 11-10 – 11-15 | Small-deck gates C1, E, F; leaf-noise study; data-scaling curve; GPU river solver |
| 11-15 – 11-17 | Real-deck networks on one flop pair; HandSetNet; first real-deck trunk; on-policy retraining |
| 11-18 – 11-27 | Multi-flop-pair training, network sweep, exact grading on 3 held-out test pairs (0.0351 → 0.0282) |
| 11-22 – 11-23 | Safe turn re-solving (gate T), strategy viewer, flop-end network label test |
| 11-27 – 12-08 | op40 retrains, frozen turn network, final grades (**0.0247**) |
| 12-09 – 12-10 | Production flop-net configs; LaTeX progress summary |

## 3. Foundations and verification (Sept – Oct)

Each layer was checked against an independent exact reference before anything was built on it.

- **Toy games:** Kuhn's value is −1/18. Leduc matches OpenSpiel exactly (288 infosets; the same CFR
  iterates). Board-Leduc (a new double-board toy game) agrees with an independent implementation
  on every history in 16 configurations, and all 15 injected bugs are caught.
- **Hold'em:**
  - The evaluator agrees with ACPC on about 30k showdowns and reproduces the counts for all 2.6 M five-card hands.
  - The range solver reproduces the tree solver to 1e-12 in lockstep.
  - On the real deck, one deal's values equal a brute-force check to 1e-11.
- **First real-deck exact solve (R4):** flops Ah7c2d / KsKd9h, limit, flop and turn only. 200 DCFR iterations reach
  **5.2e-4** in about 10 minutes (game value −0.0621).
- **Bugs this caught:**
  - numba's disk cache let the "parallel" kernel silently run serial code.
  - Later, the C1 averaging bug (§5).

## 4. Joint equity bucketing (Sept – Nov)

**Toy games (Board-Leduc, exact grading, 5 seeds, N = 5–7 ranks, k = 2–5 buckets):**
- `kmeans_2d` did **not** beat the 1-D baseline `avg_1d`: the baseline was lower in 101 of 120 cases. The gap
  closes at N = 7.
- `emd_2d` beat `kmeans_2d` modestly (lower in 87 of 120 cases, by at most 0.017).
- A likely reason: at the river, showdown value against a uniform range is linear in the average equity.
  The single-card toy deck also ties the two boards' equities together, so the real deck was needed.

**M1: one real flop pair, limit game, three streets.** The river was sampled, with 200 equity buckets
per turn deal. Each method got about 71 h of solving, then an exact grade over all 3.9 M runouts:

| | `kmeans_2d` | `avg_1d` |
|---|---|---|
| Iterations in 70.7 h | 35,108 | 54,174 |
| Exploitability at 2 h | 0.0872 | 0.0865 |
| **Exploitability at the end** | **0.0393** | 0.0792 |

On the real deck, joint buckets end **2.0× less exploitable** despite running 35% fewer iterations (one seed per method).
But M1 also showed this design can't cover the game: 3 days, a 7 GB checkpoint and a 21-hour exact check
per flop pair, for 1 of 9.3 M pairs. That led to the value-network pivot.

## 5. The value-network solver (Nov – Dec)

**Design (after DeepStack):**
1. A **counterfactual value network** gives every hand's value at the end of the turn, averaged over the river.
2. An exact flop+turn **trunk** solve per flop pair uses that network at every turn-end leaf.
3. **Safe river re-solving** (Burch et al. 2014 gadget).
4. **Exact grading** of the combined strategy on the full three-street game, so the network's error shows up
   as a real exploitability number.

**Training data:** each sample is a random turn-end state: a flop pair, turn cards, a betting line, a pot,
and two ranges (80% recursive random splits, 10% near-uniform, 10% peaked). Its river subgame is solved
by DCFR and the root counterfactual values are stored in pots. A **GPU river solver** (PyTorch, float32)
generates this data about 7.9× faster than the compiled CPU solver (about another 2.5× after
`torch.compile`); the CPU solver confirms its results to 3e-5 pots. The GPU solver also does the
on-policy solves and the exact grading.

### 5.1 Small-deck gates (5 ranks × 3 suits, limit), where everything can be graded exactly

| Gate | What it checks | Result |
|---|---|---|
| C1 | Trunk with **exact** river leaves | Failed at first: the subgame average wasn't weighted by root reach. After the fix: **0.042** at 100 its, 0.031 at 200. This is the reference for every network |
| E | Safe re-solver | Re-solving an equilibrium gives 4.0e-5 (theoretical bound 1.7e-4); *unsafe* re-solving turns 1.3e-5 into 0.028 |
| F | Trunk with a **network** leaf | First networks 0.10–0.14 against C1's 0.042; closed by data (below) |

**Models trained for gate F, and why:**

| Model | Why | Leaf error | Exact grade |
|---|---|---|---|
| Histogram MLP `joint_2d` 20×20, 200k samples | DeepStack's design | — | 0.143 |
| Per-hand MLP (no abstraction) | Remove the histogram floor | — | 0.104 |
| Per-hand, width 1000, 200 epochs (`small_limit_hand_long`) | More capacity | 11.5% | 0.084 |
| On-policy data (`op1c`) | Test whether distribution shift is the problem | 9.3% | 0.085 (no gain) |
| Hand-weighted losses (`eqw`, `eqw_br`) | Test whether error on hands outside the range drives exploitability | — | 0.109 / 0.111 (worse) |
| Ensembles of 2 / 4 / 6 / 8 seeds | Average out error | 9.3 → 7.5% | 0.072 → 0.0645 |
| **Data curve, 40k → 1.6 M samples** | Test whether data is the bottleneck | 15.1 → **6.3%** | 0.120 → **0.0435** (exact leaf: 0.041) |

- **Noise study:** exact leaves with injected random error of a set size, to measure what leaf error costs.
  - At 2.3% error: 0.044. At 8.3%: 0.081. At 17%: 0.157.
  - The cost grows faster than linearly in the error.
  - Trained networks sit on or slightly below this curve: a network costs about what random error of its size does.
- **Ensembling** plateaus at about 7.5% because about 35% of the error variance is shared across seeds.
- **Data closes the gap:** a power law with slope −0.24.

### 5.2 Real deck, one flop pair (Ah7c2d / KsKd9h): choosing the network

Hand MAE in pots on a common held-out set (mean |value| ≈ 0.25 pots):

| Network | 8k | 22k | 49k |
|---|---|---|---|
| Per-hand MLP | 0.0715 | 0.0565 | 0.0430 |
| Histogram MLP `avg_1d` (50 bins) | | 0.0538 | |
| Histogram MLP `joint_2d` (20×20) | 0.0454 | 0.0399 | 0.0372 |
| HandSetNet, pooled (d256, 4 blocks) | 0.0238 | 0.0200 | 0.0186 |
| **HandSetNet, attention (d128, 3 blocks)** | | **0.0155** | **0.0151** |

- **Joint 2-D histograms beat 1-D by 26%:** a second data point for joint equity. But they hit an
  information floor (data slope only −0.1).
- **Variants tried on the per-hand MLP at 22k:**
  - lr 3e-4 improved it (0.0565 → 0.0496).
  - A smaller network helped slightly (0.0511).
  - Gradient clipping made no difference.
  - Weight decay hurt badly (0.098 / 0.129).
- **HandSetNet** (the network in use) is one network shared across hands.
  - Each hand gets card embeddings, its equities on both boards, card-vs-board counts and both range masses.
  - Blocks pool range-weighted sums, the sums over the hands it blocks, and self-attention.
  - It ends with DeepStack's zero-sum correction.
  - It cuts the error 2.5×. Without the card features it gets 0.0282 instead of 0.0205.

**On-policy retraining.** On states from the trunk's own strategy the attention network's error was
0.0306, about twice its error on random ranges. One round of adding exactly-solved on-policy states (DeepStack's fix)
brought it to **0.0076**, against 0.0255 for the old network on the same states.

**First real-deck no-limit trunk** (`joint_2d` leaf, 100 its, A5000): about 75 s/iteration, 80 GB RAM.

### 5.3 Many flop pairs: the turn networks graded

- **Data:**
  - about 0.8 M samples from random flop pairs, plus on-policy states from 60 training pairs (later 40 more);
  - flop pairs split into train and held-out sides by isomorphism class;
  - networks selected on the on-policy error of 3 validation pairs (`val3`);
  - 3 **test** pairs drawn before any of these networks existed, never used for training or selection.
- **Grading recipe** (from 11-18): 300 trunk iterations, re-solve tolerance 1e-3 pots, all 2,070 turn deals. That costs about
  250–300 GPU-h per graded flop pair; trunks take 7–10.5 h.

| Turn network | Why | `val3` MAE | Td5c2s/As9h6c | AsKh4d/KdQdTd | KhJd9c/7h4c2c | **Mean grade** |
|---|---|---|---|---|---|---|
| Sweep best (attention d256 L4 h8) | Pick an architecture (dropout, pooling and lower lr were worse) | 0.0176 | 0.0329 | 0.0336 | 0.0388 | 0.0351 |
| `final_multi_d256L4h8` | Retrain the winner on all data | 0.0117 | 0.0272 | 0.0267 | 0.0306 | 0.0282 |
| `op40_d256L4h8_b` | + 40 more pairs' on-policy data, 23 h | 0.00968 | | | | |
| `op40_d256L4h8_long` | Same, 72 h cosine schedule | 0.00937 | | | | |
| **`op40_d256L4h8_long2` (frozen)** | Long run continued after an out-of-disk-space stop (about 109 h in total) | **0.00899** | 0.0238 | 0.0237 | 0.0267 | **0.0247** |

- **Each network generation lowered the exploitability on every test pair.** The frozen network's 23% lower validation
  error became 12% lower exploitability.
- **Where the remaining 0.0247 comes from:**
  - re-solve tolerance: about 0.005 (on the first pair, tolerance 1e-2 against 1e-3 was 0.088 against about 0.032);
  - trunk iterations: about 0.005;
  - the network: the rest.
- **Player 0** (first to act) is at a disadvantage: br₀ is between −0.07 and −0.11 on all three pairs.

### 5.4 Real-time play: turn re-solving and the viewer

**Gate T** (small deck) chose the constraint values for a safe re-solve of the turn. The trunk grades 0.0251.

| Constraint values | 100 its | 300 its |
|---|---|---|
| Trunk's averaged values (DeepStack's choice): **pass** | 0.0231 | 0.0200 |
| Best-response values: too conservative | 0.0317 | 0.0275 |
| Unsafe re-solve (no guarantee) | 0.0233 | 0.0185 |

A strategy viewer runs this chain live. On an RTX 2080 Ti a turn re-solve takes about 8 s and a river re-solve about 10 s.

### 5.5 The flop-end network (in progress)

**Goal:** real-time play from the flop needs values at the end of the flop. An exact label averages 2,070 turn
subgames (about 1,300 A5000-s). The cheaper, unbiased estimator solves K sampled turn deals and uses
the check-down value as a control variate.

**Label test** (equal labelling cost of about 40–54 A5000-h per arm; held-out MAE on 67 exact states):

| Labels | Count | MAE |
|---|---|---|
| **K = 50 (noisy)** | 3,444 | **0.0334** |
| K = 400 | 415 | 0.0592 |
| Exact | 150 | 0.0919 |

- At 150 states all three label types tie, so label noise doesn't matter at this size: **many noisy labels win.**
- A power-law fit (slope −0.28) predicts about 0.025 at 10k labels and 0.018 at 30k.
- **Production set:** 42,899 K = 50 labels, made with the frozen turn network as the leaf, plus 167 exact test states.
- **Status:** three production flop networks (d128L3, d192L4, d256L4h8) were submitted on 12-09 (jobs
  32791984–86). **All three failed within 2 minutes.** The cause isn't diagnosed yet: the logs weren't
  found at the expected path.

## 6. Compute and engineering lessons

- **Cost:**
  - M1: two 71 h solves plus about 12 h exact checks.
  - The value-net exact grades: about 3,750 GPU-h of river re-solving for the twelve full grades, with data generation and training on top.
- **Verify before building.** Every layer has an exact reference, and solvers are compared in lockstep because exact
  regret ties send free-running copies down different branches.
- **Storage:**
  - Scratch deletes files older than about 2 weeks. The 12-06 purge removed the turn-net selection
    shards; only the scores in `grades/` remain.
  - A full disk once corrupted shards that still opened, so every dataset is now read in full before training.
- **Cluster:**
  - Some nodes are excluded (full `/tmp`, slow CPUs, GTX 1080 Ti unsupported by the torch build).
  - RTX 2080 nodes accept only jobs of 1 h or less.
  - Long jobs checkpoint and resume, and trunks run from pinned commits.

## 7. Next steps

1. Diagnose and rerun the flop-end network training; test it on the 167 exact states.
2. Solve the flop in real time with it, and grade the full real-time pipeline (flop, turn and river re-solving).
3. Port the evaluator, card-removal sums and features to Omaha hands (the thesis target).

## Where things are

| What | Where |
|---|---|
| Long write-up | `docs/summary/summary.pdf` |
| Plans | `bombpot/holdem/PLAN_full_solver.md`, `bombpot/holdem/PLAN_valuenet.md` |
| Toy-game and Hold'em layer details | `bombpot/toygames/CLAUDE.md`, `bombpot/holdem/CLAUDE.md` |
| M1 details | `M1_STATUS.md` |
| Value-net run recipe, data format | `bombpot/experiments/valuenet/README.md` |
| Committed grades | `grades/valuenet/{g4final,g4frozen,turn_net}/`, `grades/flopnet_test/` |
| Turn re-solving, viewer, flop net | branches `vn-turn`, `vn-live`, `vn-viewer`, `vn-flopnet` (pushed, not merged into `valuenet`) |
| Data, networks, runs | `results/` → `/n/fs/scratch/rb5709/` (purged after about 2 weeks) |
