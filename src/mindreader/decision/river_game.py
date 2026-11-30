"""The polarised river game: exact exploitation arithmetic under uncertainty.

Setting: pot P, the opponent bets b. Their betting range is polarised: value hands (beat us) and bluffs (lose to
us); we hold a bluff-catcher. Let β = share of bluffs in the betting range.

    EV(call) = β (P + b) − (1 − β) b = β (P + 2b) − b,     EV(fold) = 0
    call  ⇔  β > α = b / (P + 2b)                        (α = the price of the call)

Equilibrium: the bettor bluffs exactly α of the time (we are indifferent) and we call P / (P + b) of the time
(the minimum defence frequency, which makes the bettor's bluffs break even).

Learning β from showdowns: with a Beta(a, b0) prior and k bluffs among n shown bets the posterior is
Beta(a + k, b0 + n − k). EV(call) is linear in β, so the Bayes decision only needs the posterior mean:
    call  ⇔  E[β | data] > α.
Uncertainty still matters for two things: the expected value of perfect information (how much better we would
do knowing β exactly), and decisions that are not linear in β (sizing, multi-street plans).
"""
from __future__ import annotations

import numpy as np

from ..bayes.beta_binomial import Beta

__all__ = ["price", "mdf", "ev_call", "equilibrium_bluff_share", "bayes_call", "evpi", "decision_regret_curve"]


def price(pot: float, bet: float) -> float:
    return bet / (pot + 2 * bet)


def mdf(pot: float, bet: float) -> float:
    return pot / (pot + bet)


def equilibrium_bluff_share(pot: float, bet: float) -> float:
    return price(pot, bet)


def ev_call(beta, pot: float, bet: float):
    return np.asarray(beta) * (pot + 2 * bet) - bet


def bayes_call(posterior: Beta, pot: float, bet: float) -> dict:
    m = posterior.mean
    return {"posterior_mean": m, "threshold": price(pot, bet), "call": bool(m > price(pot, bet)),
            "ev_call": float(ev_call(m, pot, bet)), "p_beta_above_threshold": 1 - posterior.cdf(price(pot, bet))}


def evpi(posterior: Beta, pot: float, bet: float, grid: int = 4001) -> float:
    """E[max(EV_call(β), 0)] − max(E[EV_call(β)], 0) under the posterior (numerical integration on a grid)."""
    x = (np.arange(grid) + 0.5) / grid
    w = posterior.pdf(x)
    w = w / w.sum()
    ev = ev_call(x, pot, bet)
    return float(np.sum(w * np.maximum(ev, 0)) - max(np.sum(w * ev), 0.0))


def decision_regret_curve(true_beta: float, pot: float, bet: float, ns, prior: Beta = Beta(1, 1),
                          reps: int = 4000, seed: int = 0) -> dict:
    """Expected loss (vs knowing β) of the Bayes rule and of the raw-frequency (MLE) rule after n showdowns."""
    rng = np.random.default_rng(seed)
    best = max(float(ev_call(true_beta, pot, bet)), 0.0)
    out = {"n": [], "bayes_regret": [], "mle_regret": []}
    thr = price(pot, bet)
    for n in ns:
        k = rng.binomial(n, true_beta, size=reps)
        post_mean = (prior.a + k) / (prior.a + prior.b + n)
        mle = np.where(n > 0, k / max(n, 1), 0.5)
        ev_b = np.where(post_mean > thr, ev_call(true_beta, pot, bet), 0.0)
        ev_m = np.where(mle > thr, ev_call(true_beta, pot, bet), 0.0)
        out["n"].append(int(n))
        out["bayes_regret"].append(float(best - ev_b.mean()))
        out["mle_regret"].append(float(best - ev_m.mean()))
    return out
