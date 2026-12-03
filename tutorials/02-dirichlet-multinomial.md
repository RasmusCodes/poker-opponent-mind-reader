# 02 · Several actions at once: the Dirichlet-Multinomial model

**Question.** Facing a flop bet, a player can fold, call or raise. One Beta distribution handles a yes/no tendency;
here we need a distribution over a probability *vector* θ = (θ_fold, θ_call, θ_raise) that sums to one.

## Derivation

* **Likelihood.** With counts n = (n₁, …, n_K) from N decisions, P(n | θ) ∝ Π θ_k^(n_k).
* **Prior.** θ ~ Dirichlet(α₁, …, α_K), density Γ(α₀)/Π Γ(α_k) · Π θ_k^(α_k − 1), α₀ = Σ α_k.
* **Posterior.** The product is ∝ Π θ_k^(α_k + n_k − 1): Dirichlet(α + n). Conjugacy again.

Useful consequences, each a one-line derivation from the Dirichlet's moments:

    E[θ_k | n] = (α_k + n_k)/(α₀ + N)             the predictive probability of action k next time
    Var[θ_k | n] = m_k (1 − m_k)/(α₀ + N + 1)      shrinks like 1/N
    θ_k | n ~ Beta(α_k + n_k, α₀ + N − α_k − n_k)   so each action gets an exact credible interval (tutorial 01)
    P(sequence | α) = Γ(α₀)/Γ(α₀ + N) · Π Γ(α_k + n_k)/Γ(α_k)

The Beta-Binomial model is the K = 2 special case.

**Sampling** (`Dirichlet.sample`). If g_k ~ Gamma(α_k, 1) independently, then g/Σg ~ Dirichlet(α). The web terminal
uses the same construction with a Marsaglia-Tsang Gamma sampler to draw the cloud of plausible (fold, call, raise)
distributions:

![Dirichlet](figures/02_dirichlet.png)

## Learning the prior from many players: Minka's fixed point

How strong should the prior be? Fit α to many players' counts by maximising the marginal likelihood (the Pólya
distribution), i.e. empirical Bayes (tutorial 03):

    L(α) = Σ_i [log Γ(α₀) − log Γ(α₀ + N_i) + Σ_k (log Γ(α_k + n_ik) − log Γ(α_k))]

Setting ∂L/∂α_k = 0 gives Σ_i [ψ(α₀) − ψ(α₀ + N_i) + ψ(α_k + n_ik) − ψ(α_k)] = 0, with ψ the digamma function. Minka
(2000) bounds L from below by a function whose maximiser is available in closed form, giving the multiplicative update

    α_k ← α_k · Σ_i [ψ(n_ik + α_k) − ψ(α_k)] / Σ_i [ψ(N_i + α₀) − ψ(α₀)].

Because each step maximises a lower bound that touches L at the current α, L never decreases (an MM algorithm, like
EM). `fit_polya` implements it with the package's own digamma (`special.digamma_vec`: the recurrence ψ(x) = ψ(x+1) −
1/x up to x ≥ 10, then the asymptotic series ln x − 1/(2x) − 1/(12x²) + 1/(120x⁴) − …, error below 1e-13).

**Checked against SciPy**: the same likelihood maximised with L-BFGS-B on log α (`fit_polya_scipy`) agrees to 0.2%,
and Minka's solution is never worse in likelihood (`tests/test_bayes.py`). On 2,000 simulated players with true
α = (4, 1.5, 0.8) both recover α within 15%.

## Limits

* Like the Beta model, it assumes exchangeable decisions within the cell and a fixed θ.
* The Dirichlet has one concentration α₀ for all actions: it cannot say "players differ a lot in how often they raise
  but little in how often they fold". Mixtures (a latent type, tutorial 06) or logistic-normal priors can.
