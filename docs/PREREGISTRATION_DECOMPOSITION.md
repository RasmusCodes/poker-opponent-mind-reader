# Pre-registration: where does the hybrid's gain come from? (H7-H9)

Written and committed **before** any model was fitted on the hands used here. Nothing below may change after the test
is run; any deviation will be listed in `docs/RESEARCH.md` with a reason.

## Why

The hybrid model (each player's static statistics tilted by a shared hidden state, ρ = 0.5) passed its pre-registered
replication on PokerStars $0.25/$0.50, 1-6 July 2009 (H6, [PREREGISTRATION_HYBRID.md](PREREGISTRATION_HYBRID.md)).
After that result was known, a decomposition restricted what the state belief may use (difference from the static
model, nats per decision, 95% cluster-bootstrap interval):

| the state belief uses | $0.10/$0.25, 5-6 July | $0.25/$0.50, 5-6 July |
|---|---|---|
| earlier hands and earlier decisions of the same hand (the model tested) | −0.0032 (−0.0038 to −0.0025) | −0.0085 (−0.0116 to −0.0055) |
| earlier hands only (belief frozen during a hand) | −0.0030 (−0.0037 to −0.0024) | −0.0078 (−0.0109 to −0.0049) |
| earlier decisions of the same hand only (restarts every hand) | −0.0006 (−0.0010 to −0.0002) | −0.0060 (−0.0090 to −0.0027) |
| everything so far, but no switching (one state per player) | −0.0006 (−0.0013 to +0.0002) | −0.0036 (−0.0067 to −0.0006) |

From this the findings drew two conclusions: nearly all of the gain comes from the player's earlier hands rather than
from the current hand, and the gain needs the state to change rather than one fixed state per player. Both were read
off the data that suggested them, so they count only if they hold on hands that played no part in them.

## What is known about the new hands

Only counts. The $0.25/$0.50 build holds 6-max hands for every day from 1 to 20 July. Before writing this plan I looked
at the number of hands, players and decisions per day (7-20 July: 285,369 hands and 2,515,060 decisions, between
16,348 and 22,915 hands a day) and at how many players each window design below would qualify. No model was fitted and
no score computed on 7-20 July.

One structural detail, true of every analysis of this stake including H6: its context tree (the set of situation cells)
is built from the situation paths of all of its hands, 1-20 July. It contains no outcomes.

Reference values: the code of this plan, run on the H6 window (1-6 July, already analysed; `--check`), reproduces H6's
log-losses, primary interval and decomposition to the last digit and gives the statistics below on those days. They are in
`results/REP-DECOMP-50NL/reference_1-6_july.json` and were in view when the thresholds were set.

| statistic on 1-6 July (33 players, 26,739 test decisions) | value (95% interval) |
|---|---|
| share of the gain kept with earlier hands only | 0.92 (0.87 to 0.95) |
| share kept with this hand only | 0.70 (0.42 to 0.86) |
| share kept with one fixed state per player | 0.42 (0.09 to 0.64) |
| switching minus one fixed state per player | −0.0049 (−0.0070 to −0.0032) |
| switching minus earlier hands only (what the current hand adds) | −0.0007 (−0.0009 to −0.0005) |

So the earlier wording that a fixed state per player "captures little" overstated what 1-6 July showed (42% of the
gain); H9 below tests the weaker claim that most of the gain needs the state to change.

## Data and design

HandHQ PokerStars **$0.25/$0.50** no-limit hold'em (uoftcprg/phh-dataset, MIT, commit `e47fbd5`), 6-max tables, the
same build as H6. Two consecutive windows with exactly the H6 rules:

* **W2 = 7-12 July** and **W3 = 13-18 July**; in each, train = the first 3 days, validation = day 4, test = days 5-6
  (dates in ET). 19-20 July enter only the secondary long window.
* Warm cohort per window: players with ≥ 300 hands in its training days and ≥ 300 in its test days; a random sample of
  300 if more qualify, all of them otherwise.
* HMM training players per window: the warm cohort plus other players with ≥ 200 training hands, sampled to 600 in
  total, all of them if fewer.
* Population tables (κ = 8) and showdown-strength tables: all decisions of the window's training days.
* Static model κ = 8, no forgetting. Contextual HMM K = 6, sticky 50, 40 EM iterations, 2 restarts, tol 2e-6,
  block-k-means start, **refitted in each window**. Hybrid ρ = 0.5.
* One seed, **20090718**, for every random draw (cohort samples, HMM starts, bootstrap).

Counts seen while writing (no scores): W2 has 43 eligible warm players and 331 others with ≥ 200 training hands (374 HMM
training players, all used) and 37,156 warm test decisions; W3 has 42 and 375 (417) and 33,653. Ten players qualify in
both windows. All warm players will therefore be used.

**Pooling and uncertainty.** The test decisions of W2 and W3 are pooled. Every statistic is decision-weighted. Intervals
are 95% percentile intervals from 2,000 bootstrap resamples of players; a player who qualifies in both windows is one
cluster.

**Variants** (as in `hybrid_variants`, unchanged since the decomposition): *switching* (the model tested in H6);
*earlier hands only* (belief frozen during a hand, updated when the hand ends); *this hand only* (belief restarts from
the initial distribution every hand); *one fixed state per player* (transition matrix = identity). The **share of the
gain kept** by variant v is Σ(L_static − L_v) / Σ(L_static − L_switching) over the pooled test decisions, where L is a
decision's log-loss.

## Hypotheses and decision rules

**H7.** The hybrid beats the static model again. Statistic: mean of (L_switching − L_static). **Supported** if the whole
interval lies below zero and the mean is at most −0.002 (the H6 rule). **Opposite direction** if the whole interval lies
above zero. **Not supported** otherwise.

*Gate.* H8 and H9 ask how the gain splits, so they are evaluated only if the H7 interval lies below zero; otherwise
both are **not evaluable**.

**H8.** Earlier hands carry nearly all of the gain; the decisions already made in the current hand add little.
Statistic: the share of the gain kept with earlier hands only. **Supported** if the lower end of its interval is at
least 0.75. **Opposite direction** if the upper end is below 0.5. **Not supported** otherwise.

**H9.** Most of the gain needs the state to change. **Supported** if the whole interval of (L_switching − L_fixed) lies
below zero **and** one fixed state per player keeps at most half of the gain (1 − its share ≥ 0.5, point estimate).
**Opposite direction** if that interval lies above zero. **Not supported** otherwise.

The three hypotheses make different claims and each gets its own verdict; no multiplicity adjustment. The thresholds
were set with the 1-6 July reference values in view: the share kept by earlier hands had a narrow interval there, so the
rule asks for a lower bound of 0.75 rather than only a point estimate (a draft rule, point estimate ≥ 0.75 with a lower
bound of 0.5, was dropped as too easy to pass).

## Secondary analyses (reported, no verdicts)

1. Each window on its own.
2. What the current hand adds on top of earlier hands (L_switching − L_earlier hands only) and the share kept with this
   hand only.
3. One long window, 7-20 July: train 7-13, validation 14, test 15-20 July, otherwise the same rules (counts seen: 179
   warm players; 665 others with ≥ 200 training hands, so 421 are sampled to make 600; 194,098 warm test decisions).
   All H7-H9 statistics.
4. The ρ grid {0, 0.25, 0.5, 1} on the validation and test days (pooled windows) and the validation-selected ρ.
5. The HMM alone against the static model.
6. Player-level checks of H7: how many players the hybrid predicts better (exact sign test), and the range of the pooled
   difference when each player is left out.
7. Who the players are: distinct players, how many qualify in both windows, are in the H6 cohort, play $0.10/$0.25.

## What failure would mean

* **H7 not supported:** the hybrid's gain did not hold in the later weeks of the same stake; H6 may describe one week.
  This would be reported as prominently as a success.
* **H8 not supported:** the current hand carries a real part of the gain and "nearly all from earlier hands" must be
  withdrawn; **opposite direction** would mean the hand-level state mostly absorbs the correlation of one hand's
  decisions through the shared cards, the risk tutorial 08 describes.
* **H9 not supported:** one fixed state per player does nearly as well, so the gain is a better estimate of each
  player's type rather than a deviation that comes and goes, and the explanation of why forgetting failed (H3) that rests
  on it would be withdrawn.

## Code and reproduction

`src/mindreader/experiments/replication_decomposition.py`, committed with this plan, is the code that will run:

    python -m mindreader.experiments.replication_decomposition --check   # 1-6 July: reproduces H6, writes the reference values
    python -m mindreader.experiments.replication_decomposition           # the test: results/REP-DECOMP-50NL/
