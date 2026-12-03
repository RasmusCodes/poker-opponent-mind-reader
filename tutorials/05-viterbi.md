# 05 · Viterbi: the single most likely state path

Smoothing (tutorial 04) gives the best guess of each state *separately*. Sometimes we want one coherent story: "tight
for hands 1-4, loose for 5-9, tight again". That is the path maximising P(s_1..s_T | o).

## Dynamic programming

Let δ_t(j) be the log-probability of the best path that ends in state j at time t (together with o_1..o_t). The best
path into j at t must extend the best path into some i at t − 1:

    δ_1(j) = log π_j + log b_1(j)
    δ_t(j) = max_i [δ_{t−1}(i) + log A_ij] + log b_t(j),       ψ_t(j) = argmax_i [δ_{t−1}(i) + log A_ij]

The best final state is argmax_j δ_T(j); following the back-pointers ψ from T down to 2 recovers the whole path. This is
the forward recursion with the sum replaced by a max, and it is done in logs, so no scaling is needed.

The trellis in the [HMM figure](figures/04_hmm_matrices.png) (bottom panel) shows δ as labels, the back-pointers as
lines and the winning path in blue. The terminal's Mathematics tab lets you edit the actions and watch the path flip.

## Viterbi path ≠ sequence of marginal argmaxes

The most likely *sequence* can differ from the sequence of most likely *individual states*. Example: with strong
persistence (A_ii = 0.99), one ambiguous hand inside a long tight stretch is "loose" under the marginal argmax if its
action is very loose-looking, but the Viterbi path keeps it tight because switching twice costs 2 log(0.01).
Marginal decoding maximises the expected number of correctly labelled hands; Viterbi maximises the probability of
getting the whole path exactly right. For a timeline shown to a person, the filtered probabilities (what was knowable at
the time) are usually the honest display; Viterbi is for after-the-fact segmentation.

## Verification

`tests/test_hmm_core.py` compares the path and its log-probability with exhaustive enumeration on random small HMMs.
The TypeScript port is checked against the Python output path element by element (`web/tests/parity.test.ts`).

## Limits

The max is brittle: two nearly tied paths are reported as if one were certain. Report path posterior probabilities
(or sample paths with forward-filtering backward-sampling) when the difference matters.
