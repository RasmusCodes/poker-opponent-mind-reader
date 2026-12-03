# 01 · Bayes' rule and the Beta-Binomial model

**Question.** An opponent has bet into you ten times and shown down six bluffs. How often do they bluff? How sure can
you be?

## Intuition

Before seeing anything you have a belief about the bluff frequency p: most players bluff some of the time, few bluff
always. Each shown bet is evidence. Bayes' rule says how to combine the two:

    posterior(p) ∝ prior(p) × likelihood(data | p)

The posterior is again a full distribution over p, so it answers both "what is my best guess?" and "how unsure am I?".

## Derivation

Let each of n opportunities be a yes/no event with the same probability p (exchangeable Bernoulli trials), k of them yes.

1. **Likelihood.** The probability of one particular sequence with k yes and n − k no is p^k (1 − p)^(n−k). Ignoring
   the order multiplies this by C(n, k), a constant in p.
2. **Prior.** Choose p ~ Beta(a, b), with density f(p) = p^(a−1) (1 − p)^(b−1) / B(a, b), where B(a, b) = Γ(a)Γ(b)/Γ(a+b)
   makes it integrate to one.
3. **Posterior.** Multiply and keep only what depends on p:

       f(p | k, n) ∝ p^(a−1) (1 − p)^(b−1) · p^k (1 − p)^(n−k) = p^(a+k−1) (1 − p)^(b+n−k−1)

   This is the kernel of Beta(a + k, b + n − k). The prior and posterior are in the same family: the Beta prior is
   **conjugate** to the Binomial likelihood. Learning is two additions.
4. **Posterior mean.** For Beta(α, β) the mean is α/(α + β), so

       E[p | k, n] = (a + k)/(a + b + n) = w · (k/n) + (1 − w) · a/(a + b),     w = n/(a + b + n)

   The estimate is a weighted average of the raw frequency and the prior mean. The weight w on the data grows from 0 to
   1 as n grows; a and b act like a + b pseudo-observations seen before the first real one.
5. **Posterior variance.** Var = m(1 − m)/(a + b + n + 1) with m the posterior mean: uncertainty shrinks like 1/n.
6. **Predictive probability** of the next event being "yes": ∫ p f(p | data) dp = the posterior mean.
7. **Evidence** (marginal likelihood) of the data under the prior: ∫ C(n,k) p^k (1−p)^(n−k) f(p) dp
   = C(n, k) B(a + k, b + n − k)/B(a, b): the Beta-Binomial distribution. Comparing two priors (two hypotheses about
   the player) by the ratio of their evidences is a **Bayes factor** (`log_bayes_factor`).

![prior times likelihood](figures/01_beta_update.png)

*Left: prior Beta(2, 6), likelihood of 6 bluffs in 10, posterior Beta(8, 10) with its 90% interval shaded. Right: the
same update done one observation at a time on simulated data with true p = 0.35.*

## Credible intervals: the numerical part

A 90% equal-tailed interval is [F⁻¹(0.05), F⁻¹(0.95)] where F is the Beta CDF, the regularised incomplete beta function

    I_x(a, b) = (1/B(a, b)) ∫₀ˣ t^(a−1) (1 − t)^(b−1) dt.

There is no closed form. `special.betainc_reg` evaluates it with the continued fraction (Numerical Recipes §6.4)

    I_x(a, b) = x^a (1 − x)^b / (a B(a, b)) · 1 / (1 + d₁/(1 + d₂/(1 + …)))
    d_{2m+1} = −(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)),   d_{2m} = m (b − m) x / ((a + 2m − 1)(a + 2m))

using the modified Lentz algorithm (it evaluates the fraction front to back and stops when a further term changes the
value by less than 1e-15). It converges quickly for x < (a + 1)/(a + b + 2); otherwise the symmetry
I_x(a, b) = 1 − I_{1−x}(b, a) is used. The quantile solves I_x(a, b) = q with Newton's method (the derivative of the CDF
is the density) inside a bisection bracket, so it cannot diverge (`special.beta_ppf`).

**Numerical stability.** B(a, b) overflows for large arguments, so everything works with log B(a, b) =
log Γ(a) + log Γ(b) − log Γ(a + b). The front factor is computed as exp(a log x + b log(1 − x) − log B(a, b)) with
`log1p` for log(1 − x).

**Checked against SciPy** (`tests/test_special.py`): the incomplete beta agrees with `scipy.special.betainc` to 1e-10
relative, the quantile with `scipy.stats.beta.ppf` to 1e-8, for parameters from 0.3 to 300.

## A synthetic check where the answer is known

Simulate players with known p, form the 90% interval from a Beta(1, 1) prior, and count how often it contains p.
Bayesian intervals are not built to have exact frequentist coverage, but with a flat prior they come close:

![coverage](figures/01_coverage.png)

## Assumptions and where it breaks

* **Exchangeability.** All opportunities share one p. Real opportunities differ (bet size, position, board), which is
  why the project conditions on the situation (tutorial 08) instead of pooling every "bet".
* **Stationarity.** p does not change. Tutorial 07 relaxes this.
* **The prior matters when n is small.** A Beta(1, 1) prior on a river bluff share claims ignorance; a prior fitted to
  the player pool (tutorial 03) is better calibrated. On real data the pool's prior strength a + b ranged from 9.5
  (VPIP) to 47 (3-bet) opportunities (RQ1-REAL).
* **Selection.** At a real table you only see the cards of bets that were called. In the Pluribus hands, where every
  card is known, only 28% of postflop bets reached showdown and shown bets understated the bluff share (21.6% vs 25.3%
  true; PLU-SHOWDOWN). The model is right about what it sees and wrong about what it does not.
