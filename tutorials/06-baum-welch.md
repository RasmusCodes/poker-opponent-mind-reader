# 06 · Learning the parameters: Baum-Welch (EM)

Forward-backward needs π, A and the emission tables. Where do they come from? From data, by maximising the
likelihood P(o | π, A, B), which has no closed-form maximiser because the states are unobserved.

## The EM argument

For any distribution q over state paths, Jensen's inequality gives a lower bound on the log-likelihood:

    log P(o | θ) = log Σ_s q(s) P(o, s | θ)/q(s) ≥ Σ_s q(s) log P(o, s | θ) − Σ_s q(s) log q(s).

The bound is tight when q(s) = P(s | o, θ_old). EM alternates:

* **E-step**: set q to the posterior under the current parameters, i.e. compute γ_t(i) and ξ_t(i, j) by forward-backward;
* **M-step**: maximise Σ_s q(s) log P(o, s | θ) over θ. Because log P(o, s | θ) = log π_{s1} + Σ log A + Σ log b, the
  expected complete-data log-likelihood separates and each part is a weighted multinomial maximum likelihood:

      π_i  ∝ Σ_seq γ_1(i)
      A_ij ∝ Σ_seq Σ_t ξ_t(i, j)
      B_ik ∝ Σ_seq Σ_t γ_t(i) · [o_t = k]

The bound touches the likelihood at θ_old and the M-step raises the bound, so the likelihood can never fall. Baum-Welch
climbs monotonically to a local maximum.

![EM](figures/06_baum_welch.png)

*Five random starts on 1,200 simulated hands: every curve rises monotonically; they end at different local optima,
which is why the studies use several restarts and keep the best.*

## Priors: MAP-EM and the sticky HMM

Adding Dirichlet pseudo-counts to the expected counts turns the M-step into a maximum a posteriori update, and the
monotone quantity becomes the log posterior. The contextual HMM uses this in three places:

* emission tables are smoothed along the situation tree (tutorial 03) inside every M-step;
* the transition rows get a *sticky* prior, extra mass κ_A on the diagonal (Fox et al. 2008):
  A_i· ∝ Σ_t ξ_t(i, ·) + 1 + κ_A e_i. It encodes the belief that a playing style lasts many hands and prevents the model
  from explaining noise with rapid switching;
* strength-bucket tables (what kinds of hands stand behind each kind of action, observed at showdown) shrink towards the
  pool's.

## Checked against hmmlearn

`tests/test_hmm_core.py` starts the package's `CategoricalHMM` and hmmlearn's `CategoricalHMM` (n_iter = 1,
init_params = "") from the same parameters and runs 25 EM iterations side by side: π, A and B agree to 1e-8 at every
step, the log-likelihood never decreases, the final scores agree to 1e-9, and on 1,500 simulated hands the emissions are
recovered within 0.08 of the truth (up to label switching).

## Practicalities that matter

* **Label switching.** States are exchangeable: the likelihood is unchanged if you rename them. Interpreting a state
  means reading its emission table (`state_profiles` names states relative to the pool: loose/tight,
  aggressive/passive, bluff-heavy/value-heavy, unpredictable).
* **Initialisation.** Random starts often land in poor optima. The contextual HMM starts from k-means clusters of
  40-hand blocks of each player's frequencies, then adds random restarts.
* **Choosing K.** Training likelihood can only reward more states; held-out likelihood decides (tutorial 08 shows
  why it picks more states than the number of "personalities" in the poker setting).
* **Many sequences.** Players are independent sequences sharing parameters: their expected counts simply add. The
  batched forward-backward processes 64 players at a time.
