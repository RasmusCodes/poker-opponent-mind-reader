"""The Dirichlet-Multinomial model: a distribution over several actions (fold / call / raise).

Model
-----
    θ ~ Dirichlet(α_1..α_K)                θ_k = probability of action k in this situation
    action counts n | θ ~ Multinomial(N, θ)

The Dirichlet density ∝ Π θ_k^{α_k − 1}; the likelihood ∝ Π θ_k^{n_k}. Their product is ∝ Π θ_k^{α_k + n_k − 1}:
the posterior is Dirichlet(α + n). With α_0 = Σ α_k:

    E[θ_k | n]   = (α_k + n_k) / (α_0 + N)              (= the predictive probability of action k next)
    Var[θ_k | n] = m_k (1 − m_k) / (α_0 + N + 1)
    marginal     θ_k | n ~ Beta(α_k + n_k, α_0 + N − α_k − n_k)   (exact credible intervals per action)
    evidence     P(sequence | α) = Γ(α_0)/Γ(α_0 + N) · Π Γ(α_k + n_k)/Γ(α_k)

Two categories reduce everything to the Beta-Binomial model.

Fitting α to many players' counts by maximum marginal likelihood ("empirical Bayes", the Pólya distribution)
uses Minka's fixed point ``fit_polya``; ``fit_polya_scipy`` solves the same problem with L-BFGS for comparison.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .beta_binomial import Beta
from .special import digamma_vec

__all__ = ["Dirichlet", "dm_log_evidence", "fit_polya", "fit_polya_scipy", "polya_loglik"]


@dataclass(frozen=True)
class Dirichlet:
    alpha: np.ndarray

    def __post_init__(self):
        a = np.asarray(self.alpha, dtype=float)
        if a.ndim != 1 or np.any(a <= 0):
            raise ValueError("alpha must be a 1-d vector of positive numbers")
        object.__setattr__(self, "alpha", a)

    @property
    def k(self) -> int:
        return len(self.alpha)

    @property
    def alpha0(self) -> float:
        return float(self.alpha.sum())

    @property
    def mean(self) -> np.ndarray:
        return self.alpha / self.alpha0

    @property
    def var(self) -> np.ndarray:
        m = self.mean
        return m * (1 - m) / (self.alpha0 + 1.0)

    @property
    def cov(self) -> np.ndarray:
        m = self.mean
        c = -np.outer(m, m) / (self.alpha0 + 1.0)
        np.fill_diagonal(c, self.var)
        return c

    def marginal(self, i: int) -> Beta:
        return Beta(float(self.alpha[i]), float(self.alpha0 - self.alpha[i]))

    def interval(self, i: int, level: float = 0.9) -> tuple[float, float]:
        return self.marginal(i).interval(level)

    def logpdf(self, theta) -> float:
        theta = np.asarray(theta, dtype=float)
        if np.any(theta <= 0) or abs(theta.sum() - 1) > 1e-9:
            return -math.inf
        norm = math.lgamma(self.alpha0) - sum(math.lgamma(a) for a in self.alpha)
        return norm + float(np.sum((self.alpha - 1) * np.log(theta)))

    def sample(self, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
        """Draw θ by normalising independent Gamma(α_k, 1) variables (the standard construction)."""
        n = 1 if size is None else size
        g = rng.gamma(self.alpha, 1.0, size=(n, self.k))
        out = g / g.sum(axis=1, keepdims=True)
        return out[0] if size is None else out

    def update(self, counts) -> "Dirichlet":
        counts = np.asarray(counts, dtype=float)
        if counts.shape != self.alpha.shape or np.any(counts < 0):
            raise ValueError("counts must be non-negative with the same length as alpha")
        return Dirichlet(self.alpha + counts)

    def predictive(self) -> np.ndarray:
        return self.mean

    def log_evidence(self, counts, ordered: bool = True) -> float:
        return dm_log_evidence(counts, self.alpha, ordered=ordered)


def dm_log_evidence(counts, alpha, ordered: bool = True) -> float:
    """log P(n | α) for the Dirichlet-Multinomial; ordered=True gives the probability of one particular sequence."""
    n = np.asarray(counts, dtype=float)
    a = np.asarray(alpha, dtype=float)
    a0, N = float(a.sum()), float(n.sum())
    out = math.lgamma(a0) - math.lgamma(a0 + N) + sum(math.lgamma(x + y) - math.lgamma(x) for x, y in zip(a, n))
    if not ordered:
        out += math.lgamma(N + 1) - sum(math.lgamma(x + 1) for x in n)
    return out


def polya_loglik(counts, alpha) -> float:
    """Σ_i log P(n_i | α) (ordered) over the rows of ``counts``."""
    counts = np.asarray(counts, dtype=float)
    return float(sum(dm_log_evidence(row, alpha) for row in counts))


def fit_polya(counts, alpha0=None, max_iter: int = 1000, tol: float = 1e-10) -> np.ndarray:
    """Maximum-likelihood α for the Pólya (Dirichlet-Multinomial) distribution: Minka's fixed point.

    Derivation (Minka 2000, "Estimating a Dirichlet distribution", §3): the log-likelihood
        L(α) = Σ_i [log Γ(α_0) − log Γ(α_0 + N_i) + Σ_k log Γ(α_k + n_ik) − log Γ(α_k)]
    is bounded below, via the inequalities log Γ(x+n) − log Γ(x) ≥ ..., by a function maximised at
        α_k ← α_k · Σ_i [ψ(n_ik + α_k) − ψ(α_k)] / Σ_i [ψ(N_i + α_0) − ψ(α_0)].
    Iterating this bound-maximisation never decreases L (an MM algorithm). Rows with N_i = 0 carry no
    information and are dropped.
    """
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts.sum(axis=1) > 0]
    if len(counts) == 0:
        raise ValueError("no non-empty rows")
    K = counts.shape[1]
    if alpha0 is None:
        p = (counts.sum(axis=0) + 0.5) / (counts.sum() + 0.5 * K)
        alpha = p * 2.0 * K
    else:
        alpha = np.asarray(alpha0, dtype=float).copy()
    N = counts.sum(axis=1)
    for _ in range(max_iter):
        a0 = alpha.sum()
        denom = float(np.sum(digamma_vec(N + a0) - digamma_vec(np.full_like(N, a0))))
        num = np.sum(digamma_vec(counts + alpha) - digamma_vec(np.broadcast_to(alpha, counts.shape)), axis=0)
        new = alpha * num / denom
        new = np.maximum(new, 1e-8)
        if np.max(np.abs(new - alpha) / alpha) < tol:
            alpha = new
            break
        alpha = new
        if alpha.sum() > 1e7:   # data indistinguishable from a single shared θ: α_0 → ∞
            break
    return alpha


def fit_polya_scipy(counts, alpha0=None) -> np.ndarray:
    """Same estimate with SciPy's L-BFGS-B on log α (the trusted-library comparison)."""
    from scipy.optimize import minimize
    from scipy.special import gammaln, digamma

    counts = np.asarray(counts, dtype=float)
    counts = counts[counts.sum(axis=1) > 0]
    N = counts.sum(axis=1)
    K = counts.shape[1]
    x0 = np.log(alpha0) if alpha0 is not None else np.log((counts.sum(axis=0) + 0.5) / (counts.sum() + 0.5 * K) * 2 * K)

    def f(logalpha):
        a = np.exp(logalpha)
        a0 = a.sum()
        ll = np.sum(gammaln(a0) - gammaln(N + a0)) + np.sum(gammaln(counts + a) - gammaln(a))
        g_a = np.sum(digamma(a0) - digamma(N + a0)) + np.sum(digamma(counts + a) - digamma(a), axis=0)
        return -ll, -(g_a * a)

    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-10, "ftol": 1e-15})
    return np.exp(res.x)
