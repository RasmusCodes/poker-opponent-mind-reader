# 04 · Hidden Markov models: forward and backward

**Question.** An opponent plays tight for a while, then starts raising everything. Their style is a hidden state that
persists but can change. Given the actions so far, what state are they in?

## The model

Hidden states s_t ∈ {1, …, K} follow a Markov chain; each observation depends only on the current state:

    P(s_1 = i) = π_i,     P(s_{t+1} = j | s_t = i) = A_ij,     b_t(j) = P(o_t | s_t = j)

The joint probability of a state path and the observations factorises:
P(s, o) = π_{s1} b_1(s1) Π_{t≥2} A_{s_{t−1} s_t} b_t(s_t). Summing over all K^T paths is hopeless for T in the
hundreds, but the factorisation lets us sum one step at a time.

## Forward recursion

Define α_t(j) = P(o_1, …, o_t, s_t = j). Condition on the previous state and use the Markov property:

    α_t(j) = Σ_i P(o_1..o_{t−1}, s_{t−1} = i) · P(s_t = j | s_{t−1} = i) · P(o_t | s_t = j)
           = [Σ_i α_{t−1}(i) A_ij] · b_t(j),         α_1(j) = π_j b_1(j)

and P(o_1..o_T) = Σ_j α_T(j). Cost: O(T K²) instead of O(K^T).

## Backward recursion

Define β_t(i) = P(o_{t+1}, …, o_T | s_t = i). Condition on the next state:

    β_t(i) = Σ_j A_ij b_{t+1}(j) β_{t+1}(j),         β_T(i) = 1.

## Smoothing

Because the future is independent of the past given the present state,

    γ_t(i) = P(s_t = i | o_1..o_T) = α_t(i) β_t(i) / P(o)
    ξ_t(i, j) = P(s_t = i, s_{t+1} = j | o) = α_t(i) A_ij b_{t+1}(j) β_{t+1}(j) / P(o).

γ uses future observations too, so it is for analysis after the fact (the hidden-state timelines in the terminal use
the filtered α̂, which only looks backwards).

## Scaling: why the textbook recursion fails in practice

α_t is a joint probability of t observations, so it shrinks geometrically. After about a thousand observations it
underflows double precision and every α becomes exactly zero:

![scaling](figures/04_scaling.png)

Two fixes, both implemented and tested against each other:

1. **Rescale every step** (`forward`): store α̂_t = α_t / P(o_1..o_t) and the scale factors
   c_t = P(o_t | o_1..o_{t−1}) = Σ_j (α̂_{t−1} A)_j b_t(j). Then α̂_t = (α̂_{t−1} A) ⊙ b_t / c_t sums to one (it is the
   filtered state distribution), and log P(o) = Σ_t log c_t. The backward pass reuses the same c_t:
   β̂_t = A (b_{t+1} ⊙ β̂_{t+1}) / c_{t+1}, and then γ_t = α̂_t ⊙ β̂_t needs no further normalisation.
2. **Work in logs** (`forward_log`): log α_t(j) = logsumexp_i(log α_{t−1}(i) + log A_ij) + log b_t(j), where
   logsumexp(x) = m + log Σ exp(x − m) with m = max x avoids both overflow and underflow.

The emission likelihoods themselves can be tiny (in the poker model a hand's emission is a product over several
decisions), so they are passed in as logs and each row is shifted by its maximum before exponentiating; the shifts
are added back to the log-likelihood (`scale_log_emissions`).

![HMM matrices](figures/04_hmm_matrices.png)

*A two-state opponent (tight folds 70%, loose 25%) over 12 hands. Forward probabilities react only to the past, the
smoothed ones also to the future: hand 5's raise is read as "loose" more confidently once hands 6-9 are seen.*

## Verification

`tests/test_hmm_core.py` enumerates all K^T paths for small problems and checks that the scaled and the log-space
recursions reproduce the exact likelihood and every γ to 1e-12; that Σ_t ξ_t summed over j equals Σ_{t<T} γ_t; that a
20,000-step sequence of tiny likelihoods stays finite; and that the batched forward-backward (many players' sequences
vectorised together, used for training) matches the per-sequence version.

## Assumptions

* **First-order Markov dynamics**: the next state depends only on the current one. A tilt that builds up over several
  losses violates it (it can be approximated with more states).
* **Conditionally independent emissions**: given the state, observations are independent. In poker, decisions within
  one hand share the hidden cards, so they are not; tutorial 08 shows what that does to the number of states.
* **Geometric durations**: staying in state i for d steps has probability A_ii^(d−1)(1 − A_ii), so the expected
  duration is 1/(1 − A_ii) and long, fixed-length regimes are poorly described.
