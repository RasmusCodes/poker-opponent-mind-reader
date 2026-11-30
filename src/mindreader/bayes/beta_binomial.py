"""The Beta-Binomial model: one yes/no tendency (does this player c-bet the flop?).

Model
-----
    p ~ Beta(a, b)                 prior belief about the player's frequency
    k | p ~ Binomial(n, p)         k "yes" answers in n opportunities

Bayes' rule with the Beta density ∝ p^{a−1}(1−p)^{b−1} and the likelihood ∝ p^k (1−p)^{n−k} gives a posterior
∝ p^{a+k−1}(1−p)^{b+n−k−1}: again a Beta, Beta(a + k, b + n − k). That closure is called conjugacy, and it is why
the whole update is two additions. Read a and b as pseudo-counts: the prior is worth a + b observations.

Posterior mean      (a + k) / (a + b + n)  =  w · k/n + (1 − w) · a/(a + b),   w = n / (a + b + n)
Posterior variance  m(1 − m) / (a + b + n + 1)
Predictive          P(next = yes | data) = posterior mean
Evidence            P(k | n) = C(n,k) B(a + k, b + n − k) / B(a, b)    (the Beta-Binomial pmf)

The weight w is the "reliability" of the raw frequency: half of the evidence comes from the player once
n = a + b. Baseball analysts call that n the stabilisation point; see ``stabilisation_point``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .special import beta_logpdf, beta_ppf, betainc_reg, log_beta

__all__ = ["Beta", "beta_binomial_logpmf", "log_bayes_factor", "sequential_posteriors", "stabilisation_point",
           "reliability", "fit_beta_binomial_moments", "fit_beta_binomial_ml"]


@dataclass(frozen=True)
class Beta:
    a: float
    b: float

    def __post_init__(self):
        if not (self.a > 0 and self.b > 0):
            raise ValueError(f"Beta parameters must be positive, got a={self.a}, b={self.b}")

    # --- moments -----------------------------------------------------------------------------------------
    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def var(self) -> float:
        s = self.a + self.b
        return self.a * self.b / (s * s * (s + 1.0))

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)

    @property
    def mode(self) -> float | None:
        if self.a > 1 and self.b > 1:
            return (self.a - 1) / (self.a + self.b - 2)
        return None

    @property
    def strength(self) -> float:
        """Prior strength in pseudo-observations."""
        return self.a + self.b

    # --- density, CDF, quantiles ---------------------------------------------------------------------------
    def logpdf(self, x: float) -> float:
        return beta_logpdf(x, self.a, self.b)

    def pdf(self, x) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return np.array([math.exp(self.logpdf(float(v))) if 0 < v < 1 else 0.0 for v in x])

    def cdf(self, x: float) -> float:
        return betainc_reg(self.a, self.b, x)

    def ppf(self, q: float) -> float:
        return beta_ppf(q, self.a, self.b)

    def interval(self, level: float = 0.9) -> tuple[float, float]:
        """Equal-tailed credible interval: the (1−level)/2 and (1+level)/2 quantiles."""
        lo = (1.0 - level) / 2.0
        return self.ppf(lo), self.ppf(1.0 - lo)

    def hpd_interval(self, level: float = 0.9, grid: int = 2001) -> tuple[float, float]:
        """Highest-density interval (shortest interval with the given mass), by scanning lower tail masses."""
        best = (0.0, 1.0)
        width = 2.0
        for t in np.linspace(0.0, 1.0 - level, 101):
            lo, hi = self.ppf(t), self.ppf(t + level)
            if hi - lo < width:
                best, width = (lo, hi), hi - lo
        return best

    def sample(self, rng: np.random.Generator, size=None):
        return rng.beta(self.a, self.b, size=size)

    # --- learning ------------------------------------------------------------------------------------------
    def update(self, k: float, n: float) -> "Beta":
        """Posterior after k successes in n trials (k, n may be fractional, e.g. discounted counts)."""
        if k < 0 or n < k:
            raise ValueError("need 0 <= k <= n")
        return Beta(self.a + k, self.b + n - k)

    def shrinkage_weight(self, n: float) -> float:
        """Weight of the data mean in the posterior mean: n / (a + b + n)."""
        return n / (self.a + self.b + n)

    def log_evidence(self, k: int, n: int, ordered: bool = False) -> float:
        """log P(k | n) under this prior. ordered=True drops the binomial coefficient (one particular sequence)."""
        out = log_beta(self.a + k, self.b + n - k) - log_beta(self.a, self.b)
        if not ordered:
            out += math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        return out

    def predictive_pmf(self, n: int) -> np.ndarray:
        """Beta-Binomial pmf of the number of successes in n future trials."""
        return np.exp([beta_binomial_logpmf(k, n, self.a, self.b) for k in range(n + 1)])


def beta_binomial_logpmf(k, n, a, b):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + log_beta(a + k, b + n - k) - log_beta(a, b))


def log_bayes_factor(k: int, n: int, prior_1: Beta, prior_2: Beta) -> float:
    """log P(data | H1) − log P(data | H2) for two hypotheses expressed as Beta priors.

    Example: H1 "this player bluffs a lot" = Beta(6, 4) vs H2 "rarely bluffs" = Beta(1, 9). The binomial
    coefficient cancels, so the ordered and unordered evidences give the same factor.
    """
    return prior_1.log_evidence(k, n, ordered=True) - prior_2.log_evidence(k, n, ordered=True)


def sequential_posteriors(outcomes, prior: Beta = Beta(1.0, 1.0), level: float = 0.9) -> dict:
    """Run the conjugate update one observation at a time and keep every intermediate posterior.

    Returns arrays (length T+1, index 0 = prior) of a, b, mean, lower, upper: the numbers behind the
    "posterior over time" charts in the tutorials and the web app.
    """
    outcomes = np.asarray(outcomes, dtype=float)
    a = prior.a + np.concatenate([[0.0], np.cumsum(outcomes)])
    b = prior.b + np.concatenate([[0.0], np.cumsum(1.0 - outcomes)])
    lo_q = (1.0 - level) / 2.0
    lower = np.array([beta_ppf(lo_q, x, y) for x, y in zip(a, b)])
    upper = np.array([beta_ppf(1.0 - lo_q, x, y) for x, y in zip(a, b)])
    return {"a": a, "b": b, "mean": a / (a + b), "lower": lower, "upper": upper}


def stabilisation_point(prior: Beta) -> float:
    """n at which the raw frequency and the prior get equal weight: n* = a + b."""
    return prior.a + prior.b


def reliability(n, prior: Beta):
    """Expected correlation between two independent samples' frequencies of size n, across players whose true
    frequencies follow the prior: ρ(n) = n / (n + a + b). Derivation in tutorials/03-hierarchical-models.md."""
    n = np.asarray(n, dtype=float)
    return n / (n + prior.a + prior.b)


def fit_beta_binomial_moments(k, n) -> Beta:
    """Method-of-moments estimate of a population Beta prior from per-player (k_i, n_i).

    With p_i ~ Beta(a, b) and k_i ~ Bin(n_i, p_i), the raw frequencies f_i = k_i / n_i satisfy
    E f = μ and Var f_i = μ(1−μ)[ρ + (1−ρ)/n_i] with ρ = 1/(a+b+1) (the intra-class correlation).
    Weighted by n_i we solve for ρ, then a + b = 1/ρ − 1. Falls back to a weak prior when the observed spread
    is no larger than binomial noise (no detectable between-player variation).
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(k) < 2:
        raise ValueError("need at least two players")
    w = n / n.sum()
    mu = float(np.sum(k) / np.sum(n))
    mu = min(max(mu, 1e-6), 1 - 1e-6)
    f = k / n
    s2 = float(np.sum(w * (f - mu) ** 2)) * len(k) / (len(k) - 1)
    mean_inv_n = float(np.sum(w / n))
    base = mu * (1 - mu)
    rho = (s2 / base - mean_inv_n) / (1 - mean_inv_n) if mean_inv_n < 1 else 0.0
    if not np.isfinite(rho) or rho <= 1e-6:
        strength = 1e6  # no between-player spread detectable: an extremely strong prior at the pooled mean
    else:
        strength = 1.0 / min(rho, 0.999) - 1.0
    strength = max(strength, 0.02)
    return Beta(mu * strength, (1 - mu) * strength)


def fit_beta_binomial_ml(k, n, init: Beta | None = None, max_iter: int = 200, tol: float = 1e-10) -> Beta:
    """Maximum marginal likelihood (type-II ML) for the population prior, by Minka's fixed-point iteration.

    Maximise L(a, b) = Σ_i log B(a + k_i, b + n_i − k_i) − log B(a, b). Setting the gradient to zero and using
    ψ(x + m) − ψ(x) as a positive weight gives the multiplicative updates
        a ← a · Σ_i [ψ(a + k_i) − ψ(a)] / Σ_i [ψ(a + b + n_i) − ψ(a + b)]
        b ← b · Σ_i [ψ(b + n_i − k_i) − ψ(b)] / Σ_i [ψ(a + b + n_i) − ψ(a + b)]
    which increase L monotonically (Minka 2000). This is the two-category case of ``dirichlet.fit_polya``.
    """
    from .dirichlet import fit_polya
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    counts = np.stack([k, n - k], axis=1)
    start = None if init is None else np.array([init.a, init.b])
    alpha = fit_polya(counts, alpha0=start, max_iter=max_iter, tol=tol)
    return Beta(float(alpha[0]), float(alpha[1]))
