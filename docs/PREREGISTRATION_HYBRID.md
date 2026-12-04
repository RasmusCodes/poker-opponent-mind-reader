# Pre-registration: confirmatory replication of the hybrid model (H6)

Written and committed **before** the replication data were downloaded. The only thing known about them is the folder
name and the byte sizes of its first 1,000 files (listed on 27 November while choosing the original stake). Nothing
below may change after the data are read; any deviation will be listed in `docs/RESEARCH.md` with a reason.

## Why

The exploratory analysis EXP-HYBRID (designed after the pre-registered H2 result was known) found that letting the
contextual HMM's hidden states tilt each player's own static statistics,

    E_d[s] ∝ p_static(d) · (θ[s, c_d] / θ_pool[c_d])^ρ,

improved test log-loss over the static model by 0.0032 nats per decision (95% CI −0.0038 to −0.0025) on HandHQ PokerStars
$0.10/$0.25, with ρ = 0.5 chosen on the validation day. Because the idea and ρ were chosen after seeing that data, the
result counts only if it replicates on data that played no part in it.

## Data

HandHQ PokerStars **$0.25/$0.50** no-limit hold'em (`PS-2009-07-01_2009-07-23_50NLH_OBFU` in uoftcprg/phh-dataset,
MIT, commit `e47fbd5`), never used before in this project. Same processing as the original study: 6-max tables only,
hands replayed with the same code, duplicates removed by (hand id, player, decision number). Only hands from 1-6 July
2009 are used; if the folder holds 6-max hands after 6 July, they are ignored.

## Splits, cohorts, seeds (identical rules to the original study, new seed)

* train 1-3 July · validation 4 July · test 5-6 July (ET).
* Warm cohort: players with ≥ 300 hands in train and ≥ 300 in test; a random sample of 300 (numpy seed 20261204); all
  eligible players if fewer than 300.
* HMM training players: the warm cohort's training hands plus training hands of other players with ≥ 200 train hands,
  sampled (same seed) to 600 players in total.
* Population tables (κ = 8) and the strength tables are fitted on all 1-3 July decisions of this stake.

## Fixed configuration (nothing is tuned on the replication data for the primary test)

| Component | Setting (as selected on the original stake) |
|---|---|
| static model | hierarchical Dirichlet, κ = 8, no forgetting, no deviation transfer |
| contextual HMM | K = 6, sticky 50, 40 EM iterations, 2 restarts, tol 2e-6, block-k-means start, seed 20261204; refitted on this stake's training data |
| hybrid | ρ = 0.5 |

## Primary hypothesis

**H6.** On warm-cohort test decisions, the hybrid has lower log-loss than the static model.

Statistic: decision-weighted mean of (log-loss hybrid − log-loss static), with a 95% cluster-bootstrap interval over
players (2,000 resamples, seed 20261204). **Supported** if the whole interval lies below zero **and** the mean difference
is at most −0.002 nats per decision (the practical threshold of the original pre-registration). **Opposite direction**
if the whole interval lies above zero. **Not supported** otherwise.

## Secondary analyses (reported, no verdicts)

1. The ρ grid {0, 0.25, 0.5, 1} on validation and test, and the validation-selected ρ.
2. Transfer: the HMM fitted on the original $0.10/$0.25 stake applied unchanged (states and transitions), ρ = 0.5.
3. The HMM alone against the static model (H2 on a second stake).
4. The share of warm-cohort players who also appear at $0.10/$0.25 (descriptive).

## What failure would mean

If H6 is not supported, the original 0.003 improvement was either a product of choosing the model after seeing the
data or specific to one stake, and the project's conclusion stays: per-player statistics are the model to beat, and
shared hidden states add nothing reliable on top of them. That result will be reported as prominently as a success.
