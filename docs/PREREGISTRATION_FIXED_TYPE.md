# Pre-registration: one fixed state per player with its own tilt, on an untouched stake (H10-H13)

Written and committed **before** the data were downloaded. The only things known about them are the folder name, its
1,198 files and their total size, 843 MB (GitHub's tree listing, read on 5 December 2026 while choosing the stake).
Nothing below may change after the data are read; any deviation will be listed in `docs/RESEARCH.md` with a reason.

## Why

H9 ([PREREGISTRATION_DECOMPOSITION.md](PREREGISTRATION_DECOMPOSITION.md)) found that one fixed state per player keeps
69% (54% to 81%) of the hybrid's gain over the static model on PokerStars $0.25/$0.50, 7-18 July. After that result was
known, the exploratory analysis EXP-FIXED-SHARE asked why the same variant had kept only 18% at $0.10/$0.25. Its
answers, read off the data that suggested them:

1. **The tilt.** ρ = 0.5 was chosen on validation for the switching hybrid and reused for the fixed type. Chosen on
   validation for the fixed type itself (grid 0.25, 0.5, 1), it was 0.25 at every stake, and one fixed state then kept
   most of the gain.
2. **History length.** Players with longer histories gained less from the fixed type's pooling: keeping 40% of each
   $0.10/$0.25 player's hands raised the share from 18% to 70%, and within each stake the third of players with the
   longest histories gained least.

| statistic (exploratory; 95% intervals resample players) | $0.10/$0.25, 5-6 July | $0.25/$0.50, 5-6 July | $0.25/$0.50, 7-18 July |
|---|---|---|---|
| share of the gain kept by one fixed state, ρ = 0.25 | 0.78 (0.66 to 0.90) | 0.86 (0.74 to 1.04) | 0.84 (0.77 to 0.94) |
| the same with ρ = 0.5 (as tested in H9) | 0.18 (−0.09 to 0.37) | 0.42 (0.09 to 0.64) | 0.69 (0.54 to 0.81) |
| fixed type, ρ 0.25 minus ρ 0.5 (nats per decision) | −0.0019 | −0.0038 | −0.0012 (−0.0022 to −0.0001) |
| pooling at ρ 0.5, longest minus shortest history third | +0.0023 | (not computed) | +0.0081 (+0.0027 to +0.0127) |

These count only if they hold on hands that played no part in them. Every 6-max hand of $0.10/$0.25 and $0.25/$0.50 has
now been analysed, so the test needs a new stake.

## The stake

HandHQ PokerStars **$1/$2** no-limit hold'em (`PS-2009-07-01_2009-07-23_200NLH_OBFU` in uoftcprg/phh-dataset, MIT,
commit `e47fbd5`), never used before in this project. It is the same site and file format as both stakes analysed so
far, so the pipeline is unchanged; it has about the volume of $0.25/$0.50 (1,198 files and 843 MB against 1,231 files
and 814 MB); and it is the next PokerStars stake in the dataset (there is no $0.50/$1 folder). The other untouched
folders were not considered further: other sites bring other software and player pools, and the higher PokerStars
stakes are smaller.

Same processing as before: 6-max tables only, hands replayed with the same code, duplicates removed by (hand id, player,
decision number): `python -m mindreader.datasets.phh_build --source handhq200`. The context tree (the set of situation
cells) is built from the situation paths of all of the stake's hands, as for the other stakes; it contains no outcomes.
Before the test is run, only the build's counts (files, hands, decisions, dates) will be looked at.

## Design (the H6 rules, three windows)

* **W1 = 1-6 July, W2 = 7-12 July, W3 = 13-18 July**; in each, train = the first 3 days, validation = day 4, test =
  days 5-6 (dates in ET). 19-23 July are not used.
* Warm cohort per window: players with ≥ 300 hands in its training days and ≥ 300 in its test days; a random sample of
  300 if more qualify, all of them otherwise. A window in which nobody qualifies is skipped.
* HMM training players per window: the warm cohort plus other players with ≥ 200 training hands, sampled to 600 in
  total, all of them if fewer.
* Population tables (κ = 8) and showdown-strength tables: all decisions of the window's training days.
* Static model κ = 8, no forgetting. Contextual HMM K = 6, sticky 50, 40 EM iterations, 2 restarts, tol 2e-6,
  block-k-means start, **refitted in each window**.
* **Switching hybrid: ρ = 0.5. Fixed type: the same fitted HMM with the transition matrix set to the identity (one
  state per player for the whole window), ρ = 0.25**; it is also scored at ρ = 0.5 for H12 and H13. Nothing is tuned
  on this stake.
* One seed, **20090723**, for every random draw (cohort samples, HMM starts, bootstrap).
* **Minimum sample.** If fewer than 30 distinct players qualify as warm over the three windows, no model is fitted and
  every verdict below is "not evaluable".

**Pooling and uncertainty.** The test decisions of all windows are pooled. Every statistic is decision-weighted.
Intervals are 95% percentile intervals from 2,000 bootstrap resamples of players; a player who qualifies in more than
one window is one cluster.

**Definitions.** L is a decision's log-loss under the static model (L_static), the switching hybrid (L_switch) or the
fixed type with tilt ρ (L_fixed,ρ). The **share of the gain kept** by the fixed type is
Σ(L_static − L_fixed,0.25) / Σ(L_static − L_switch). For H13 the units are player-windows; a unit's **history** is its
number of decisions in the window's training and validation days. Units are split into thirds at the 1/3 and 2/3
quantiles of history (a unit on a cut goes to the lower third), and a third's **pooling** is the mean of
(L_fixed,0.5 − L_static) over its test decisions.

## Hypotheses and decision rules

**H10.** The hybrid beats the static model on a third stake. Statistic: mean of (L_switch − L_static). **Supported** if
the whole interval lies below zero and the mean is at most −0.002 (the H6 rule). **Opposite direction** if the whole
interval lies above zero. **Not supported** otherwise.

*Gate.* H11-H13 ask what the states add and how the gain splits, so they are evaluated only if the H10 interval lies
below zero; otherwise all three are **not evaluable**.

**H11.** With its own tilt, one fixed state per player keeps about three quarters of the hybrid's gain or more.
Statistic: the share of the gain kept. **Supported** if the point estimate is at least 0.75 **and** the lower end of its
interval at least 0.5. **Opposite direction** if the upper end is below 0.5 (most of the gain would then need the state
to switch). **Not supported** otherwise.

**H12.** The fixed type predicts better with the lighter tilt. Statistic: mean of (L_fixed,0.25 − L_fixed,0.5).
**Supported** if the whole interval lies below zero. **Opposite direction** if it lies above zero. **Not supported**
otherwise.

**H13.** Players with longer histories gain less from the fixed type's pooling. Statistic: pooling of the
longest-history third minus pooling of the shortest-history third, with its interval from the same player resamples
(all of a player's units move together). **Supported** if the whole interval lies above zero. **Opposite direction** if
it lies below zero. **Not supported** otherwise.

The four hypotheses make different claims and each gets its own verdict; no multiplicity adjustment. The thresholds
were set with the exploratory values above and the reference values below in view. H11's point threshold sits just
under the exploratory 0.78 to 0.86, so the test fails if those values were optimistic; its lower bound asks that "most
of the gain" hold with 95% confidence.

## Reference values (already used data)

The code of this plan, run on $0.25/$0.50 7-12 and 13-18 July with the H7-H9 seed (`--check`), reproduces
REP-DECOMP-50NL's test log-loss for every variant in each window and pooled, and EXP-FIXED-SHARE's two shares and its
three history thirds, all to within 1e-10 (18 checks). On those days it gives
(`results/REP-FIXED-200NL/reference_50nl_7-18_july.json`):

| statistic on $0.25/$0.50 7-18 July (75 players, 70,809 test decisions) | value (95% interval) |
|---|---|
| H10: hybrid minus static | −0.0082 (−0.0106 to −0.0059) |
| H11: share of the gain kept by the fixed type, ρ = 0.25 | 0.84 (0.77 to 0.94) |
| H12: fixed type, ρ 0.25 minus ρ 0.5 | −0.0012 (−0.0022 to −0.0001) |
| H13: pooling, longest minus shortest history third | +0.0081 (+0.0027 to +0.0127) |

All four would have been supported there, H12 only just (its interval ends at −0.0001). Those days helped suggest the
hypotheses, so this says only that the rules can be met. If the new stake has about as many players, H12 is the one most
likely to fail by chance even if the tilt claim is true.

## Secondary analyses (reported, no verdicts)

1. Each window on its own.
2. The fixed type at ρ = 0.5: its share of the gain (H9's statistic), and the switching part (L_switch − L_fixed) at
   both tilts.
3. The other H7-H9 variants: earlier hands only and this hand only (H8 on a third stake).
4. The ρ grid {0.25, 0.5, 1} for the fixed type and for the switching hybrid, on the validation and test days, and each
   one's validation-selected ρ.
5. The HMM alone against the static model (H2 on a third stake).
6. Player-level checks of H10: how many players the hybrid predicts better (exact sign test), and the range of the
   pooled difference when each player is left out.
7. The history thirds at ρ = 0.25, and per-player gains against history.
8. State structure per window: the between-player share of the smoothed state probabilities, the time in a player's
   main state, the median expected duration.
9. Who the players are: distinct players, players in more than one window, players who also appear at $0.25/$0.50 or
   $0.10/$0.25.

## What failure would mean

* **H10 not supported:** the hybrid's gain did not reach a third stake and may be specific to the two lower ones. This
  would be reported as prominently as a success, and H11-H13 could not be read.
* **H11 not supported:** the high share with ρ = 0.25 was partly a product of choosing ρ on the data that showed it, or
  switching carries more of the gain on this stake.
* **H12 not supported:** the lighter tilt is not reliably better for the fixed type, and the explanation that the
  borrowed ρ = 0.5 over-tilts it loses its support.
* **H13 not supported:** no evidence that longer histories leave less for pooling; that explanation stays a post-hoc
  reading.

A technical failure on the new stake (for example a hand the build cannot parse) would be fixed in the build or the
failing line only, recorded as a deviation with its commit, before any statistic is printed.

## Code and reproduction

`src/mindreader/experiments/replication_fixed_type.py` (committed in `23e363d`, with a fix to `--check` in `a90b168`,
both before this plan) is the code that will run:

    python -m mindreader.datasets.phh_build --source handhq200              # after this plan is pushed
    python -m mindreader.experiments.replication_fixed_type --check         # the reference values above
    python -m mindreader.experiments.replication_fixed_type                 # the test: results/REP-FIXED-200NL/

`--window W1 W2 W3` computes windows in separate processes; each window is cached with the commit that computed it, and
the full run uses only windows computed by the same clean commit.
