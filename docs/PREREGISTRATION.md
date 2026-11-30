# Pre-registration

Written and committed **before** any model was scored on the real-data test period (5-6 July 2009) and before the
synthetic exploitation study (RQ5) was run. Everything below is fixed in advance: data, splits, cohorts, models,
hyper-parameter grids, metrics, tests and the decision rules for calling a hypothesis supported. Deviations, if any,
will be listed in `docs/RESEARCH.md` under "Deviations from the pre-registration" with a reason.

What had already been looked at when this was written: the size and date range of the HandHQ 6-max subset, players'
hand counts per day, and development runs on **synthetic** data only (a 2-state switcher where the HMM beat the static
model, and the finding that full deviation transfer over-fits with a weak prior). No real-data model was fitted.

## Data

* **HandHQ PokerStars $0.10/$0.25 no-limit hold'em, 6-max tables only**, 1-6 July 2009 (ET), from the public PHH
  dataset (uoftcprg/phh-dataset, MIT licence, commit `e47fbd5`). 1,790,777 hands kept after replay (hands occurring in
  two files are de-duplicated by hand id), 36,740 anonymised players. Hole cards are known only when shown at showdown.
* **Pluribus**: the 10,000 six-handed hands of Brown & Sandholm (2019) from the same dataset, every hole card known.

## Splits (chronological, by hand timestamp)

| Period | Dates (ET) | Use |
|---|---|---|
| train | 1-3 July | population tables, HMM parameters, logistic regression |
| validation | 4 July | hyper-parameter selection only |
| test | 5-6 July | final scoring, once |

Models keep updating online through validation and test from actions they have already seen (as at a table), but
their fitted parameters come from the training period only.

## Cohorts

* **Warm cohort**: players with ≥ 300 hands in train and ≥ 300 hands in test; a random sample of 300 (numpy seed
  20261129). Primary analysis.
* **Cold cohort**: players with no train hands and ≥ 200 test hands; a random sample of 300 (same seed). Secondary.
* **HMM training players**: the warm cohort's training hands plus training hands of other players with ≥ 200 train
  hands, sampled (same seed) to 600 players in total.

## Models and hyper-parameter grids (selected on validation log-loss)

| Model | Grid |
|---|---|
| population | κ = 8 (fixed) |
| frequency (HUD at family × street) | add-one (fixed) |
| leaf_frequency (finest situation) | add-one (fixed) |
| static (hierarchical Dirichlet, shrink to population) | κ ∈ {2, 4, 8, 16, 32} |
| forgetting (static with decay λ per hand) | κ = static's best; λ ∈ {0.9, 0.95, 0.98, 0.99, 0.995, 0.998} |
| mixture (contextual HMM, no switching) | K ∈ {2, 3, 4, 6} |
| hmm (contextual HMM) | K ∈ {2, 3, 4, 6} × sticky ∈ {10, 50} |
| logistic | C = 1 (fixed) |

## Metrics

Primary: mean log-loss per decision (nats) on the warm cohort's test decisions. Secondary: Brier score, top-1
accuracy, the cold cohort's log-loss, and calibration tables. Differences between models: decision-weighted mean
difference with a 95% cluster-bootstrap interval over players (2,000 resamples) and a two-sided bootstrap p-value.
A difference is called *practically meaningful* only if it is at least 0.002 nats per decision.

## Hypotheses

* **H1 (RQ1, observations needed).** For each pre-listed statistic (VPIP, PFR, 3-bet, fold to 3-bet, flop c-bet,
  fold to flop c-bet, flop check-raise, river bet when checked to), the empirical-Bayes stabilisation point n* = a + b of
  a Beta prior fitted on training players predicts the split-half reliability measured on other players: the observed
  reliability at n ∈ {n*/2, n*, 2n*} is within ±0.10 of n/(n + n*) for at least 80% of (statistic, n) cells.
* **H2 (RQ2, HMM vs static).** The HMM selected on validation has lower warm-cohort test log-loss than the static
  model selected on validation.
* **H3 (RQ3, adaptation).** The forgetting model selected on validation has lower warm-cohort test log-loss than the
  static model (that is, some adaptation helps out of sample).
* **H4 (RQ4, small samples).** On the cold cohort, the static hierarchical model has lower test log-loss than both
  raw-frequency models (frequency and leaf_frequency).

H2-H4 form one family: Holm-adjusted p < 0.05 **and** a practically meaningful difference are both required for
"supported". A result in the opposite direction is reported as such.

* **H5 (RQ5, exploitation, synthetic).** Against each pre-listed opponent profile (stationary tight, loose, passive,
  aggressive, bluff-heavy, value-heavy; slow, fast and bluff/value switchers; tilter; exploiter), 8 seeds × 3,000
  hands each, decks shared across hero strategies (common random numbers). Hero strategies: baseline, exploit-population,
  exploit-static, exploit-hmm, exploit-oracle (true state). H5a: exploit-static and exploit-hmm earn more than the
  baseline (bb/100, paired across seeds) against most profiles. H5b: exploit-hmm earns more than exploit-static
  against the switching profiles but not against the stationary ones. Reported with 95% intervals over seeds; this is
  a simulation, so the result says what the method can do against these opponents, not at a real table.

## What would count as failure

H2 false would mean the dynamic model adds nothing over static statistics for real micro-stakes players over a
two-day horizon; that is a publishable answer to RQ2 and will be reported as the headline if it happens.
