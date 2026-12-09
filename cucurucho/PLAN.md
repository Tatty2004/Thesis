# Cucurucho double board: plan and feasibility (2026-12-09)

A first solver for **Cucurucho**, a stepping stone to full PLO5 double board. It lives in the
top-level package `cucurucho/` on branch `cucurucho` (worktree `wt/cucurucho`). It does not
import `bombpot/`, so the thesis layers' "no multiway" rule doesn't apply to it. The user asked
for up to 6 players on 2026-12-09.

## 1. The game, exactly

| | |
|---|---|
| Players | n = 2 to 6, seats 1..n in action order |
| Deck | 52 cards, no jokers |
| Ante | every player puts in 1 (bomb pot); starting pot P0 = n |
| Deal | 5 hole cards each, then two 3-card flops, board A and board B, dealt at once |
| Betting | **one round, flop only, sequential in seat order.** Each player either **bets B = P0 = n** (the fixed amount, equal to the starting pot) or **folds**. There is no check and no raise. Later players see every earlier choice. |
| No contest | If every earlier player folded, the last player wins the pot without acting. Whenever exactly one player is left after everyone has acted, that player wins the pot with no showdown. |
| Runout | If 2 or more players bet, the turn and river are dealt on both boards, with no more betting. |
| Showdown | **High only.** Each board is worth half the pot. On each board, every bettor makes the best 5-card hand from **exactly 2 of their 5 hole cards and exactly 3 of the 5 board cards** (standard Omaha). Best hand wins that half, and ties split it equally. One player can win both halves (scoop). |
| Folding | A folder loses their ante and nothing more. |
| Payoffs | Net chips in antes. Results are reported in antes per hand, and the per-seat results sum to zero. |

Card counts: n = 6 uses 30 hole + 6 flop + 4 turn/river cards = 40, leaving 12 in the deck, so every
table size fits.

**Rules risks the tests must pin down** (PLO mistakes that look right):
- A hand uses exactly 2 hole cards. Four hearts in hand with one on the board is not a flush. A
  board straight or quads doesn't play for you. You can't play 1 hole card + 4 board cards.
- A hand uses exactly 3 board cards, even when the board alone is better.
- The 5-card ranking: A-2-3-4-5 is the lowest straight (the wheel), no wrap-around (Q-K-A-2-3), and
  kickers compare in full.
- Each board is judged separately. A three-way tie on one board splits that half three ways.
- Folded players don't win a share, and their cards are still out of the deck (card removal).
- Odd chips: none in EV terms; payouts are fractional.

**Outside references for the tests:** `pokerkit` (its `OmahaHoldemHand` evaluates exactly 2 hole +
3 board; it goes into the torch env), plus a brute-force pure-Python ranker written separately from
the fast evaluator, plus hand-made edge cases for every point above.

## 2. Size of the problem

| | |
|---|---|
| Hands per player for a given flop pair | C(46,5) = 1,370,754 |
| Flop pairs | 407 M ordered; ~9.3 M up to suit symmetry and board swap (same count as the thesis's double-board hold'em) |
| Decision points per (hand, flop pair) | n = 2: 2, n = 3: 6, 4: 14, 5: 30, 6: 62 (seat k sees 2^(k-1) histories of earlier bets/folds) |
| Runouts (turn + river on both boards) | n = 2: 353,430; n = 6: 10,920 |

**What this means:**
- **The game tree is tiny:** each player decides once, between two actions. All the difficulty is in the
  private information: 1.37 M hands × millions of flop pairs. A per-board table, as in M1,
  can't cover "every board". The strategy has to be **a network that reads the cards** and
  generalizes to boards it never saw, as the turn net does.
- **No search is needed at play time.** After the flop there are no more decisions, so a trained policy
  answers any spot (n, seat, earlier actions, hand, both flops) in one forward pass.
- **Showdowns are the main cost.** For each sampled deal, I evaluate every player's hand on both boards
  over R sampled runouts (n × 2 boards × 100 two-plus-three combinations per runout). That one table
  covers every subset of bettors, so all 2^n ways the betting could go are scored from the same
  numbers. My estimate, to be measured in step 0: about 10^9 five-card evaluations per second per
  GPU, so about 8k six-player deals per second at R = 100. Even 10x slower would only raise section 5's
  total to ~2-3k GPU-h.
- **No datasets to store.** Self-play makes its own data on the fly, so the scratch purge can only
  touch checkpoints, and those are small (~10-50 MB) and get backed up to home.

## 3. Method

All models output P(bet | n, seat, earlier actions, 5 hole cards, flop A, flop B).

**Self-play core (shared by models A and B): Deep CFR with exact continuations.**
For each sampled deal and each seat k, enumerate every history of earlier actions (weighted by
how likely the earlier players' current strategies make it). For each one, compute the exact
value of betting and of folding: n ≤ 6, so the later players' 2^(n-k) action combinations can be
enumerated with their probabilities instead of sampled. The only Monte Carlo is in the runouts
and in which deals are drawn. The advantage network learns v(bet) − v(fold) with linear-CFR
weights; the current strategy is regret matching on it; a second network learns the average
strategy (this is the one that gets played). In two-player zero-sum games this approaches Nash, up
to the networks' error.
With 3 or more players there is no guarantee, so we measure how far from equilibrium it is
(section 4); Pluribus used the same kind of self-play successfully in 6-player poker.

**Network:** a set transformer over the 11 cards (rank, suit and role embeddings:
hole / flop A / flop B), plus inputs for n, seat and the earlier actions. Training applies
random suit permutations and board swaps, so the network learns those symmetries.

### Preliminary models

| | Model | Inputs | Purpose |
|---|---|---|---|
| **A1** | **Pure self-play, SD-CFR** (regret network, linear CFR weights, exact action values) | raw cards only | The CFR family: Nash guarantee heads-up; what Pluribus-style self-play uses |
| **A2** | **Pure self-play, MMD** (magnetic mirror descent, all-actions policy update with the exact action values, annealed regularization) | raw cards only | The policy-gradient family, which a 2025-26 benchmark found as good as or better than the CFR family |
| **A3** | **Pure self-play, fictitious play** (best response to the average profile, average net updated with step 1/t) | raw cards only | The method that found near-equilibria in 3-player jam/fold poker, a game with this one's structure |
| B | Best of A1-A3 + equity features | raw cards + Monte Carlo equity per board, scoop chance, pot share (vs random hands) | Tests whether hints speed up learning or improve the result |
| C | Joint equity buckets + tabular CFR | buckets of (equity A, equity B, scoop) per (n, seat, history) | Non-neural baseline using the thesis's main idea (joint bucketing); no network at all |
| — | Baselines | | always bet; bet if pot-share equity clears the pot odds; random |

Train each one for n = 2 (exploitability is well defined there) and n = 6 (the target). Add n = 3
if there's time. Next step after these: a single network for every n from 2 to 6.

### What the research says (checked 2026-12-09)

- **CFR family.** Deep CFR (Brown et al. 2019) learns regrets with a network. Single Deep CFR
  (Steinberger 2019) drops the average-strategy network and did better in poker. DREAM and ESCHER
  remove the need for a game model by sampling. Here we *have* the model, and each spot is
  enumerable exactly, so we take exact action values and skip their variance-reduction machinery.
  One simplification is specific to this game: each player acts once, so a player's own reach is
  always 1 and the average strategy is a plain weighted mean of the iterates.
- **Policy gradient family.** Magnetic mirror descent (Sokota et al., ICLR 2023) converges to
  regularized (quantal response) equilibria in two-player zero-sum games and is competitive with CFR
  in tabular self-play. The ICLR 2026 benchmark "Reevaluating Policy Gradient Methods for
  Imperfect-Information Games" (Rudolph et al.) found tuned MMD/PPO as good as or better than NFSP,
  PSRO, ESCHER and R-NaD in large games. Its last iterate is the strategy, so no averaging is needed.
- **Three or more players.** CFR then only guarantees a coarse correlated equilibrium, not Nash.
  Pluribus (Brown & Sandholm 2019) succeeded anyway, but empirically. Ganzfried & Sandholm (AAMAS
  2008, IJCAI 2009) computed 3-player jam/fold hold'em strategies (one round, fold or bet a fixed
  amount, like Cucurucho) with fictitious-play-style iteration, and verified ex post that no player
  could gain more than 0.5% of the buy-in by deviating. Ganzfried (2020) reports fictitious play
  approximating Nash better than CFR in random multiplayer games. Hence A3, and hence measuring
  every model the same way: per-seat best-response gains (NashConv) on held-out boards.
- **Rules reference.** pokerkit's `OmahaHoldemHand` accepts 5 hole cards and applies the exactly-2 /
  exactly-3 rule (checked: four hearts in hand + one on board is not a flush; a board straight
  doesn't play). The fast evaluator is checked against it, against a separately written slow
  ranker, and on all 2,598,960 five-card hands.

## 4. Gates

Each step must pass before the next starts. Numbers get recorded in `cucurucho/RESULTS.md`.

0. **Rules + evaluator.** The fast evaluator agrees with the pure-Python brute force and with pokerkit on ≥ 10^6 random
   (hand, board) pairs for n = 2..6, and passes every edge case in section 1. Equity of fixed matchups
   agrees with pokerkit within the Monte Carlo error. Measure evaluations per second (CPU numba and GPU).
1. **Exact small game, 2 players.** A 21-card deck (7 ranks × 3 suits), one fixed flop pair: 3,003 × 252
   hand pairs × 30 runouts, solved exactly (sequence-form LP or CFR to 1e-9). Pass: the same self-play
   code, trained on this small game, reaches an exploitability below 1% of the pot, computed exactly.
2. **Exact restricted game, 3 players.** Full deck, one flop pair. The other 46 cards are split into
   three 12-card pools for the players' hands (~200 hands each) and a 10-card pool for the turns and
   rivers (all 1,260 runouts enumerated), so every payoff and the learned strategy's NashConv are
   exact. Pass: NashConv falls as training goes on and ends far below the baselines'.
3. **Full game.** Estimated best response per seat, on held-out flop pairs (split by suit-symmetry
   class, never trained on): sample infosets, and for each one estimate v(bet) and v(fold) under
   the others' strategies with enough inner samples to keep the "max of two noisy estimates" bias
   below the confidence interval. Report heads-up exploitability and 6-max NashConv with 95% CIs,
   plus a round-robin of A / B / C / baselines.

## 5. Feasibility and cost

**Feasible.** Of everything in this project, this game is the easiest to compute: one decision per player, no
search at play time, and no stored datasets. The hard parts are getting the rules exactly right (step 0) and
measuring multiway quality honestly (step 3).

| Step | Work | Compute |
|---|---|---|
| 0 | evaluator (numba + torch GPU), game, deal symmetries, tests | CPU minutes |
| 1-2 | exact small games, learner smoke runs | < 20 GPU-h |
| A, B | Deep CFR, n = 2 and 6, ~50-100 M deals each | ~4 × 10-20 GPU-h |
| C | equity features for buckets + tabular CFR | ~20 GPU-h |
| 3 | best-response estimates and round-robin on held-out boards | ~50-100 GPU-h |
| **Total** | | **~200-300 GPU-h**, far below the grades so far (~750 GPU-h each) |

**Risks**
- **Multiway equilibrium:** with 3 or more players, self-play has no convergence guarantee and equilibria aren't unique. Mitigation: report NashConv, not "solved".
- **Best-response bias:** estimates of the best response are biased upward (the max of two noisy estimates). Mitigation: large inner samples, separate samples to pick the action and to score it.
- **Pure self-play may learn slowly:** PLO5 strength depends on the 2+3 combinations, blockers and two boards at once. Model B exists to show how much hints help.
- **Scratch purge:** keep code in git and back checkpoints up to home. The torch env needs rebuilding ~12-20.

## 6. Toward PLO5 double board

These carry over unchanged: the evaluator, the deal and symmetry code, the card-set network, the multiway
best-response harness, and the rules tests. New work needed: turn and river betting with several sizes. That
needs search plus value networks, like the thesis's turn net, heads-up first.

## 7. Play any board

`python -m cucurucho.play --n 6 --seat 3 --before BF --hand AhKh7c7d2s --flops QhJh4c/9s8s2d`
prints P(bet), EV(bet) and EV(fold) for each model.
