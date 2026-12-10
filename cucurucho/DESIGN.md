# Cucurucho build: modules, contracts, ownership (2026-12-09)

This file is the contract between the parallel build streams. The rules and the reasons are in
PLAN.md. If a contract has to change, the owner changes this file in the same commit and tells
main (the orchestrating session). Nobody edits a module they don't own. If you need something
from another stream, write a local helper in your own module and say so in your report.

## Streams, branches, worktrees, ownership

| Stream | Branch / worktree | Owns |
|---|---|---|
| core | `cc-core`, `wt/cc-core` | `cucurucho/cards.py`, `reference.py`, `evaluator.py`, `evaluator_torch.py`, `rules.py`, `profile.py`, `deals.py`, `equity.py`, `encode.py`, `policy.py`, `bench.py`; `tests/cucurucho/test_cc_cards*`, `test_cc_evaluator*`, `test_cc_rules*`, `test_cc_profile*`, `test_cc_deals*` |
| exact | `cc-exact`, `wt/cc-exact` | `cucurucho/exact/` (small-deck HU game, 3-player pool game, exact solvers, exact exploitability/NashConv); `tests/cucurucho/test_cc_exact*` |
| selfplay | `cc-selfplay`, `wt/cc-selfplay` | `cucurucho/selfplay/` (nets, trainer, SD-CFR, MMD, FP, model B option); `scripts/ionic/cc_train.sbatch`; `tests/cucurucho/test_cc_selfplay*` |
| buckets | `cc-buckets`, `wt/cc-buckets` | `cucurucho/features.py`, `cucurucho/tabular/` (joint equity buckets + tabular CFR = model C); `tests/cucurucho/test_cc_features*`, `test_cc_tabular*` |
| eval | `cc-eval`, `wt/cc-eval` | `cucurucho/evaluate/` (Monte Carlo best response, NashConv, round robin, baselines), `cucurucho/play.py`; `scripts/ionic/cc_eval.sbatch`; `tests/cucurucho/test_cc_evaluate*`, `test_cc_play*` |
| main | `cucurucho`, `wt/cucurucho` | PLAN.md, DESIGN.md, RESULTS.md, `cucurucho/__init__.py`, merges |

**Test files:** every test under `tests/cucurucho/` is named `test_cc_*.py`, and the folder has no
`__init__.py`. The repo's pytest uses the default (prepend) import mode, so a `tests/cucurucho/__init__.py`
makes the test folder import as `cucurucho` and hide the real package, and basenames must be unique
across `tests/` (`tests/test_rules.py` and a `test_features.py` already exist). Changed by core 2026-12-09.

Merge order into `cucurucho`: core first (in milestones), then exact, buckets, selfplay, eval as they
pass their tests. Main merges; streams then `git merge cucurucho` into their own branch.

## Environment and cluster

- Python: `/n/fs/scratch/rb5709/envs/torch/bin/python` (torch 2.15 + CUDA 13.2, numba, numpy, scipy,
  h5py, pokerkit installed 2026-12-09). Run code with `PYTHONPATH=<your worktree>` so your copy wins.
  The package `cucurucho` must not import `bombpot` (tests may, as an outside reference).
- The login host has no GPU. GPU tests: `srun -p all --gres=gpu:1 -c 4 --mem=16G --time=00:30:00
  --exclude=$CC_EXCLUDE <cmd>` (RTX 2080 Ti nodes accept only jobs <= 1 h). Longer jobs: `sbatch -p cs,all`.
- `CC_EXCLUDE=node007,node011,node012,node013,node014,node015,node016,node021,node206,node805,node806,node807,node808`
  (full /tmp, slow, GTX 1080 Ti without kernels for this torch, or GPUs full).
- Every Slurm job requests CPUs, memory and a time limit. Wait >= 60 s between squeue/sacct checks.
  Don't scancel (ask main). Don't traverse /n/fs. Local runs: <= 16 cores, `nice`, <= 16 GB.
- Long jobs run from a pinned snapshot, not your live worktree:
  `git worktree add --detach /n/fs/ugrad/ug27/rb5709/wt/cc-runs/<short sha> <sha>`, then submit from there.
- Outputs: `/n/fs/scratch/rb5709/cucurucho/` (`runs/<name>/`, `eval/`, `cache/`). Scratch is purged
  after ~2 weeks: back up small results (json, csv, yaml, checkpoints < 50 MB) to
  `~/thesis_backup/cucurucho/` (home quota: ~1.3 GB free, so keep it small).
- Budget tonight, all streams together: <= 40 GPUs at once (<= 10 per stream), <= 400 GPU-h total.
- Commit often to your own branch, with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  No pushes (the SSH key needs the user). Don't commit data or anything with the user's email.

## Conventions

- **Cards:** int 0..51, `card = 4 * rank + suit`; rank 0..12 = 2..A; suit 0..3 = c, d, h, s.
  Strings like `"Ah"`, `"AhKh7c7d2s"`. Arrays are int64 (torch) / int64 or int8 (numpy).
- **Hand values:** int32, **higher is better**. Two hands tie exactly when their values are equal. The
  5-card value is the standard ranking: 7,462 distinct classes, with the wheel A-2-3-4-5 the lowest
  straight and no wrap-around.
- **PLO value:** `plo_value(hole5, board5)` = max over the C(5,2) = 10 hole pairs × C(5,3) = 10 board triples.
- **Seats:** `0..n-1` in action order (seat 0 acts first), n in 2..6. Ante 1, bet B = n.
- **Histories:** seat k sees `h` in `[0, 2^k)`, where bit j (j < k) is 1 if seat j bet. Seat n-1 at
  h = 0 has no decision: it wins the pot. Treat its bet probability there as 1, and never train on it.
- **Bettor set S:** a bitmask over seats, the final set of players who bet. The no-contest seat counts
  as a bettor.
- **Deal table W:** float32 `[B, 2^n, n]`: `W[b, S, i]` = expected fraction of the pot that seat i
  wins when the bettors are S (0 if i is not in S), averaged over runouts. `W[b, 0, :] = 0`.
  Each row with |S| = 1 is that seat getting 1. Every row S != 0 sums to 1.
- **Payoff:** `u_i(S) = W[S, i] * (n + n|S|) - 1 - n * [i in S]` (antes plus one bet per bettor). It sums
  to 0 over i.
- **Policy tensor P:** float `[B, n, 2^(n-1)]`: `P[b, k, h]` = probability that seat k bets at history h
  (entries h >= 2^k are ignored).
- **Units:** antes per hand. Exploitability (n = 2) = (gain_0 + gain_1) / 2. NashConv = sum of the
  per-seat gains of a best response. Report both with 95% confidence intervals when estimated.

## Core API (owner: core)

```python
# cards.py
parse_cards(s: str) -> np.ndarray; format_cards(a) -> str; FULL_DECK; small_deck(ranks, suits) -> np.ndarray
# reference.py   (slow, pure Python, written independently of evaluator.py)
ref_rank5(cards5) -> tuple   # comparable tuple (category, kickers...)
ref_plo(hole5, board5) -> tuple
# evaluator.py   (numba / numpy, CPU)
rank5(cards5: int array[..., 5]) -> int32[...]          # table over C(52,5) sorted-5 indices
plo_value(hole: [..., 5], board: [..., 5]) -> int32[...]
# evaluator_torch.py   (GPU; same numbers as evaluator.py)
plo_value_t(hole: LongTensor[..., 5], board: LongTensor[..., 5]) -> IntTensor[...]
# rules.py
payoffs(W: [B, 2^n, n], n) -> U: [B, 2^n, n]           # u_i(S) as above
deal_tables(holes [B,n,5], flops [B,2,3], runouts [B,R,4] or None, R=None, gen=None, deck=None) -> W [B,2^n,n]
    # runouts: (turnA, riverA, turnB, riverB) per sampled runout, without replacement from the cards
    # left in `deck` (default 52). runouts=None and R=None: enumerate every runout exactly (small games).
# profile.py   (exact dynamic program over the 2^n action vectors; torch, any device)
action_values(W, P) -> (Q [B, n, 2^(n-1), 2], reach [B, n, 2^(n-1)], V [B, n])
    # Q[b,k,h,a]: expected payoff to seat k given history h was reached and seat k plays a (0 fold, 1 bet),
    #             all later seats following P; reach[b,k,h]: prob of h from the earlier seats' P;
    #             V[b,k]: seat k's expected payoff under P. Brute-force checked in tests.
# deals.py
@dataclass Deals: holes [B,n,5] long, flops [B,2,3] long, W [B,2^n,n] float32 (all on one device)
class DealSource(Protocol): n: int; device; def sample(self, B: int, gen: torch.Generator) -> Deals
FullDealSource(n, R=64, split="train"|"heldout"|"any", device="cuda")      # full 52-card game
sample_opponents(hero_hole [B,5], flops [B,2,3], n, seat, M, gen) -> holes [B,M,n,5]  # others uniform
canonical_flop_pair(flops [2,3]) -> tuple   # suit permutation, card order inside a flop, board swap
is_heldout(flops [B,2,3], salt="cucurucho-0", frac=0.05) -> bool [B]; TEST_FLOP_PAIRS (on the held-out side)
# equity.py
mc_equity(holes [B,5], flops [B,2,3], n_opp: int, samples: int, gen) -> dict(eqA, eqB, scoop, share) [B] each
    # vs n_opp uniformly random opponent hands, random runouts; share = expected pot fraction when all bet
# encode.py   (the one infoset encoding every network uses)
encode(holes [B,5], flops [B,2,3], n: int|[B], seat: int|[B], h: int|[B]) -> (cards [B,11] long, roles [11] long, ctx [B,C] float)
    # cards: 5 hole, flop A (3), flop B (3); roles 0 hole, 1 flop A, 2 flop B; ctx: one-hot n (2..6),
    # one-hot seat (0..5), earlier actions (5 slots: +1 bet, -1 fold, 0 none), #bettors so far, #to act after
# policy.py
class Policy(Protocol): name: str; def prob_bet(self, holes [B,5], flops [B,2,3], n, seat, h) -> Tensor[B]
profile_tensor(policy | list[Policy] (one per seat), holes [B,n,5], flops [B,2,3], n) -> P [B, n, 2^(n-1)]
save_policy(policy, dir); load_policy(dir) -> Policy  # dir holds policy.json (kind, args) + weights
```

Milestones: **M1** cards + reference + evaluator (CPU) + exhaustive checks; **M2** rules + profile +
CPU deal_tables + tests; **M3** GPU evaluator + FullDealSource + sample_opponents + canonical
flops + held-out split + mc_equity + encode + policy; **M4** bench numbers in RESULTS-core.md. After
each milestone: commit and SendMessage main ("core M<k> ready at <sha>").

## Exact games (owner: exact)

```python
SmallDeckHU(flops="AcKdQh/JcTd9h", ranks=8..A, suits c,d,h)  # 21 cards, 3003 x 252 hand pairs, 30 runouts
    .sample(B, gen) -> Deals     # uniform deals, exact W (all 30 runouts)
    .solve() -> (equilibrium Policy, game value)       # LP (HiGHS) or CFR to 1e-9
    .exploitability(policy) -> float                    # exact, antes per hand
Pools3(flops=<fixed>, hands_per_pool=200, seed)         # 3 players, disjoint 12-card pools, 10-card runout pool
    .sample(B, gen) -> Deals; .nash_conv(policy | list) -> (total, per-seat gains)   # exact
```
Both also return baselines' numbers (always bet, 50/50, equity threshold) for scale.

## Self-play (owner: selfplay)

All three train on any `DealSource` (so the gates' exact games and the full game use the same
code) and export one `Policy`:
- **A1 SD-CFR**: regret network, linear CFR weights, exact action values from `profile.action_values`.
  Each player acts once, so its own reach is 1 and the average strategy is the weighted mean of the
  iterates (store iteration nets or distil into one average net).
- **A2 MMD**: magnetic mirror descent / PPO-style all-actions update with the exact Q values; entropy
  and the magnet annealed to small; last iterate exported.
- **A3 FP**: (smoothed) fictitious play: best response to the current average profile from the
  exact advantages, average net updated toward it with step 1/t (or a 2/(t+2) schedule).
- **B**: the best of A1-A3 with `features.equity_features` appended to ctx (after buckets lands).

Network `CardSetNet`: rank / suit / role embeddings → transformer encoder (d 128, 3 layers, 4 heads)
→ pooled card vector, computed once per (hand, flops) and reused for all 2^k histories of a seat →
MLP head on [card vector, ctx]. Augmentation: random suit permutation and board swap.

## Features and model C (owner: buckets)

```python
equity_features(holes [B,5], flops [B,2,3], n: int, gen, samples=...) -> F [B, d]   # documented columns
class BucketPolicy(Policy)    # tabular strategy over (n, seat, h, joint bucket), saved with save_policy
```
Model C = joint (equity A × equity B (× scoop)) buckets + tabular linear CFR / DCFR with exact
continuations over sampled deals. Plus `ThresholdPolicy` (bet if share-equity >= a pot-odds threshold).

## Evaluation (owner: eval)

```python
br_gains(policies (one per seat), n, seat, hero_samples, opp_samples M, runouts R, split="heldout")
    -> dict(gain, gain_ci, value, value_ci, br_value_split)   # nested sampling: max over the hero's
       # infoset-conditional estimates (never per deal); also a split-sample estimate (choose on half,
       # score on the other half) to bound the max-of-noise bias
nash_conv(policies, n, ...) -> total and per-seat gains with CIs
round_robin(models: dict[name, Policy], n, seatings, deals) -> table of antes/hand with CIs
```
Gate for eval: on SmallDeckHU its estimates match `exploitability()` within their CIs.
`python -m cucurucho.play --model DIR --n 6 --seat 3 --before BF --hand AhKh7c7d2s --flops QhJh4c/9s8s2d`
prints P(bet) and Monte Carlo EV(bet), EV(fold) against the same model in the other seats.
