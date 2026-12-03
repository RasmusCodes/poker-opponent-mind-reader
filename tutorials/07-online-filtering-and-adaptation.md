# 07 · Online filtering and how fast to adapt

At the table there is no future to smooth with. Each decision must be predicted from the past only, and the model must
update as actions arrive. This tutorial covers the two ways to adapt (a dynamic model or forgetting) and the
bias-variance trade-off that decides how fast either should move.

## The filter

The scaled forward variable is already the filtered distribution: α̂_t(j) = P(s_t = j | o_1..o_t). One step is

    predict:  P(s_t | o_1..o_{t−1}) = α̂_{t−1} A
    update:   α̂_t ∝ (α̂_{t−1} A) ⊙ b_t                                   (Bayes' rule with the new evidence)

and the predictive distribution of the next action in situation c is Σ_s P(s_t = s | past) θ[s, c, ·].

In poker the state is held fixed within a hand, so `ContextualHMM.filter` updates the belief after every decision of
the hand with that decision's likelihood, applies showdown evidence only when the hand ends (cards are not visible
before that), and moves the belief through A between hands. `tests/test_contextual_hmm.py` checks that the filter is
causal: predictions for the first half of a sequence are identical whether or not the second half exists.

## Forgetting: the model-free way to adapt

Instead of a state model, discount old evidence. With a decay λ per hand, each count is replaced by λ·count before new
data arrive, so data k hands old weigh λ^k and the effective memory is Σ_k λ^k = 1/(1 − λ) hands. This is exponential
smoothing applied to Dirichlet counts.

## Bias against variance, derived

Suppose a frequency jumps by ±Δ between regimes that last D hands on average (switch probability h = 1/D per hand),
and the estimate is an exponentially weighted average of noisy per-hand observations with variance σ².

* **Variance.** With weights (1 − λ)λ^k on independent noise, the variance is σ²(1 − λ)² Σ λ^(2k) = σ²(1 − λ)/(1 + λ).
* **Staleness bias.** k hands after a switch the estimate still puts weight λ^k on the old regime, so its bias is about
  Δλ^k. The time since the last switch is geometric, P(k) = h(1 − h)^k, so

      E[bias²] ≈ Δ² Σ_k h(1 − h)^k λ^(2k) = Δ² h / (1 − (1 − h)λ²).

Their sum is minimised at an interior λ that moves towards 1 as regimes get longer:

![forgetting](figures/07_forgetting.png)

*Left: the approximation for three regime lengths. Right: the simulation (RQ3-SYN). The best fixed λ moved from 0.80
(regimes of 20 hands) to 0.995 (no switching), and the HMM, which learns how rare switches are and resets quickly
after one, beat the best fixed memory at every regime length.*

## What real players did (RQ3-REAL, pre-registered H3)

On the HandHQ test days every amount of forgetting hurt. The best value on validation was λ = 0.998 (memory about 500
hands); it was still worse than remembering everything by +0.014 nats per decision on the test days, and stronger
forgetting was monotonically worse. Within this six-day sample, micro-stakes players' tendencies were stable enough that
throwing away old hands cost more than it gained. That says nothing about months or years, where players do change.

An exploratory check of *event-driven* change (tilt) on the same data did not find the folklore effect: in the hand
after losing at least 20 big blinds, players bet or raise slightly *less* often than their own statistics predict
(−0.8 percentage points relative to neutral hands), and after winning 20 big blinds even a little less (−1.4). Big pots
of either sign are followed by slightly more cautious play (EXP-TILT; see docs/RESEARCH.md for the intervals and the
caveats about how a hand's result is reconstructed).

## Limits

* The bias-variance formula assumes a two-level jump process and treats the per-hand evidence as Gaussian noise; it
  guides intuition, it is not used to set λ (validation data do that).
* Forgetting cannot tell a switch from a run of noise; an HMM can, but only if its states describe the regimes that
  actually occur.
