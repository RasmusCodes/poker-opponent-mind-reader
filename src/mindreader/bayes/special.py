"""Special functions written out from first principles.

Everything Bayesian in this package reduces to a handful of special functions:

* ``log Γ(x)``: we use ``math.lgamma`` (correctly rounded C library) and a vectorised NumPy wrapper.
* ``ψ(x) = d/dx log Γ(x)`` (digamma): recurrence + asymptotic series, implemented here.
* ``B(a, b) = Γ(a)Γ(b)/Γ(a+b)``: in log space to avoid overflow.
* ``I_x(a, b)``: the regularised incomplete beta function = the Beta CDF, by Lentz's continued fraction.
* The Beta quantile ``I_x^{-1}``: a safeguarded Newton iteration bracketed by bisection.

Each is checked against SciPy in ``tests/test_special.py``; the TypeScript port in ``web/src/engine/special.ts``
implements the same algorithms and is checked against golden values exported from here.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["lgamma", "log_beta", "digamma", "digamma_vec", "betainc_reg", "beta_ppf", "beta_logpdf", "logsumexp"]

_TINY = 1e-300


def lgamma(x: float) -> float:
    return math.lgamma(x)


def log_beta(a: float, b: float) -> float:
    """log B(a, b) = log Γ(a) + log Γ(b) − log Γ(a + b)."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def digamma(x: float) -> float:
    """ψ(x) for x > 0.

    Shift x upwards with ψ(x) = ψ(x + 1) − 1/x until x ≥ 10, then use the asymptotic expansion
    ψ(x) ≈ ln x − 1/(2x) − Σ_n B_{2n} / (2n x^{2n})
         = ln x − 1/(2x) − 1/(12x²) + 1/(120x⁴) − 1/(252x⁶) + 1/(240x⁸) − 1/(132x¹⁰).
    The first omitted term is 691/(32760 x¹²): about 4e-12 at x = 6.5 but 2e-14 at x = 10, hence the shift to 10.
    """
    if x <= 0:
        raise ValueError("digamma is implemented for x > 0 only")
    acc = 0.0
    while x < 10.0:
        acc -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    series = f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))
    return acc + math.log(x) - 0.5 / x - series


def digamma_vec(x) -> np.ndarray:
    """Vectorised ψ with the same recurrence and series (x below 1e-300 is not supported)."""
    x = np.asarray(x, dtype=float).copy()
    if np.any(x <= 0):
        raise ValueError("digamma is implemented for x > 0 only")
    acc = np.zeros_like(x)
    for _ in range(11):
        small = x < 10.0
        if not small.any():
            break
        acc[small] -= 1.0 / x[small]
        x[small] += 1.0
    f = 1.0 / (x * x)
    series = f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))
    return acc + np.log(x) - 0.5 / x - series


def _beta_continued_fraction(a: float, b: float, x: float, max_iter: int = 500, eps: float = 1e-15) -> float:
    """Continued fraction for I_x(a, b) (modified Lentz, as in Numerical Recipes §6.4).

    I_x(a,b) = x^a (1-x)^b / (a B(a,b)) · 1/(1+ d1/(1+ d2/(1+ ...)))  with
    d_{2m+1} = −(a+m)(a+b+m) x / ((a+2m)(a+2m+1)),   d_{2m} = m(b−m) x / ((a+2m−1)(a+2m)).
    It converges fast for x < (a+1)/(a+b+2); otherwise use the symmetry I_x(a,b) = 1 − I_{1−x}(b,a).
    """
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = _TINY if abs(d) < _TINY else d
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))           # even step
        d = 1.0 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1.0 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))  # odd step
        d = 1.0 + aa * d
        d = _TINY if abs(d) < _TINY else d
        c = 1.0 + aa / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError(f"incomplete beta continued fraction did not converge (a={a}, b={b}, x={x})")


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b) = P(X ≤ x) for X ~ Beta(a, b)."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = a * math.log(x) + b * math.log1p(-x) - log_beta(a, b)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _beta_continued_fraction(a, b, x) / a
    return 1.0 - math.exp(log_front) * _beta_continued_fraction(b, a, 1.0 - x) / b


def beta_logpdf(x: float, a: float, b: float) -> float:
    if x <= 0.0 or x >= 1.0:
        if (x == 0.0 and a == 1.0) or (x == 1.0 and b == 1.0):
            return -log_beta(a, b)
        return -math.inf
    return (a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - log_beta(a, b)


def beta_ppf(q: float, a: float, b: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Quantile of Beta(a, b): solve I_x(a, b) = q.

    Newton's method on F(x) − q with F' = pdf, starting from the mean; whenever a Newton step leaves the
    current bracket [lo, hi] (maintained from the sign of F(x) − q) we bisect instead. The bracket always
    contains the root, so the iteration cannot diverge, and near the root it converges quadratically.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    x = a / (a + b)
    for _ in range(max_iter):
        f = betainc_reg(a, b, x) - q
        if abs(f) < tol:
            return x
        if f > 0:
            hi = x
        else:
            lo = x
        dens = math.exp(beta_logpdf(x, a, b)) if 0.0 < x < 1.0 else 0.0
        step_ok = False
        if dens > 0 and math.isfinite(dens):
            xn = x - f / dens
            if lo < xn < hi:
                step_ok = True
                if abs(xn - x) < tol * max(1.0, abs(x)):
                    return xn
                x = xn
        if not step_ok:
            x = 0.5 * (lo + hi)
        if hi - lo < tol:
            return 0.5 * (lo + hi)
    return x


def logsumexp(a, axis=None, keepdims: bool = False) -> np.ndarray:
    """log Σ exp(a) computed stably: m + log Σ exp(a − m) with m = max(a)."""
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis) if axis is not None else out.reshape(())
    return out
