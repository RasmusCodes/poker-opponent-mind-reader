import numpy as np
import pytest
from scipy import stats

from mindreader.bayes import (Beta, ContextTree, Dirichlet, EmpiricalBayesBeta, PlayerContextModel, fit_polya,
                              fit_polya_scipy, log_bayes_factor, polya_loglik, reliability, sequential_posteriors,
                              smooth_tree)
from mindreader.bayes.beta_binomial import beta_binomial_logpmf
from mindreader.poker.context import FAMILIES, FAMILY_LEGAL


def test_conjugate_update_and_moments():
    post = Beta(2, 3).update(7, 10)
    assert (post.a, post.b) == (9, 6)
    assert post.mean == pytest.approx(stats.beta(9, 6).mean())
    assert post.var == pytest.approx(stats.beta(9, 6).var())
    lo, hi = post.interval(0.9)
    assert (lo, hi) == pytest.approx(stats.beta(9, 6).interval(0.9), rel=1e-9)


def test_posterior_mean_is_shrinkage():
    prior = Beta(6, 14)               # mean 0.3, strength 20
    post = prior.update(8, 10)        # raw 0.8
    w = prior.shrinkage_weight(10)
    assert post.mean == pytest.approx(w * 0.8 + (1 - w) * 0.3)


def test_beta_binomial_pmf_matches_scipy():
    for k in range(0, 13):
        assert np.exp(beta_binomial_logpmf(k, 12, 2.5, 4.0)) == pytest.approx(stats.betabinom(12, 2.5, 4.0).pmf(k))


def test_bayes_factor_sign():
    bluffer, honest = Beta(6, 4), Beta(1, 9)
    assert log_bayes_factor(6, 10, bluffer, honest) > 0
    assert log_bayes_factor(0, 10, bluffer, honest) < 0


def test_sequential_posteriors_end_state():
    out = sequential_posteriors([1, 0, 1, 1], Beta(1, 1))
    assert out["a"][-1] == 4 and out["b"][-1] == 2
    assert np.all(out["lower"] <= out["mean"]) and np.all(out["mean"] <= out["upper"])


def test_empirical_bayes_recovers_population_prior():
    rng = np.random.default_rng(0)
    true = Beta(12, 28)               # mean 0.3, strength 40
    p = rng.beta(true.a, true.b, size=3000)
    n = rng.integers(20, 200, size=3000)
    k = rng.binomial(n, p)
    eb = EmpiricalBayesBeta("ml").fit(k, n)
    assert eb.prior.mean == pytest.approx(0.3, abs=0.01)
    assert eb.prior.strength == pytest.approx(40, rel=0.15)
    mm = EmpiricalBayesBeta("moments").fit(k, n)
    assert mm.prior.strength == pytest.approx(40, rel=0.25)
    assert reliability(40, eb.prior) == pytest.approx(0.5, abs=0.06)


def test_dirichlet_basics():
    d = Dirichlet([2.0, 3.0, 5.0])
    assert np.allclose(d.mean, [0.2, 0.3, 0.5])
    s = d.sample(np.random.default_rng(1), 20000)
    assert np.allclose(s.mean(axis=0), d.mean, atol=0.01)
    assert d.marginal(2).mean == pytest.approx(0.5)
    assert d.logpdf([0.2, 0.3, 0.5]) == pytest.approx(stats.dirichlet([2, 3, 5]).logpdf([0.2, 0.3, 0.5]))


def test_minka_fixed_point_matches_scipy_and_truth():
    rng = np.random.default_rng(3)
    alpha = np.array([4.0, 1.5, 0.8])
    thetas = rng.dirichlet(alpha, size=2000)
    N = rng.integers(10, 60, size=2000)
    counts = np.array([rng.multinomial(n, t) for n, t in zip(N, thetas)])
    a1 = fit_polya(counts)
    a2 = fit_polya_scipy(counts)
    assert np.allclose(a1, a2, rtol=2e-3)
    assert polya_loglik(counts, a1) >= polya_loglik(counts, a2) - 1e-3
    assert np.allclose(a1, alpha, rtol=0.15)


def _tree():
    t = ContextTree.empty(FAMILIES, FAMILY_LEGAL)
    a = t.add_path(["POST_FACING", "flop", "bet_small", "IP/hu", "dry/spr>6"])
    b = t.add_path(["POST_FACING", "flop", "bet_large", "IP/hu", "dry/spr>6"])
    c = t.add_path(["POST_UNOPENED", "river", "initiative", "OOP/hu", "wet/spr2-6"])
    return t, a, b, c


def test_smooth_tree_backoff_and_legality():
    t, a, b, c = _tree()
    counts = np.zeros((len(t), 6))
    counts[a] = [10, 0, 30, 0, 0, 0]          # fold 10, call 30
    th = smooth_tree(counts, t, kappa=5.0)
    assert np.allclose(th.sum(axis=1), 1.0)
    assert np.all(th[:, ~FAMILY_LEGAL[4]][4] == 0)
    # the unseen sibling b inherits its parent's distribution (which is dominated by a's counts)
    parent = t.parent[b]
    assert np.allclose(th[b], th[parent])
    assert th[a][2] > th[b][2] * 0.99          # observed cell leans further towards call
    assert th[c][1] == pytest.approx(1 / 3)    # untouched family: uniform over its 3 legal actions


def test_player_context_model_shrinks_and_forgets():
    t, a, b, c = _tree()
    pop = smooth_tree(np.zeros((len(t), 6)), t, kappa=5.0)
    m = PlayerContextModel(t, pop, kappa=4.0, transfer=1.0)
    for _ in range(40):
        m.start_hand("p")
        m.observe("p", a, 0)                    # always folds to small flop bets
    p_a = m.predict("p", a)
    p_b = m.predict("p", b)                     # deviation transfers to the unseen big-bet cell
    assert p_a[0] > 0.85 and p_b[0] > 0.6
    plain = PlayerContextModel(t, pop, kappa=4.0)
    for _ in range(40):
        plain.start_hand("p")
        plain.observe("p", a, 0)
    assert plain.predict("p", b)[0] == pytest.approx(pop[b][0])   # no transfer: the unseen cell stays at the pool
    f = PlayerContextModel(t, pop, kappa=4.0, forgetting=0.8)
    for _ in range(40):
        f.start_hand("p")
        f.observe("p", a, 0)
    for _ in range(40):
        f.start_hand("p")
        f.observe("p", a, 2)                    # switches to calling
    # effective memory Σ 0.8^k ≈ 5 calls, prior 4 × 1/3: (5 + 4/3) / (5 + 4) ≈ 0.70
    assert f.predict("p", a)[2] == pytest.approx((sum(0.8 ** k for k in range(40)) + 4 / 3) /
                                                  (sum(0.8 ** k for k in range(40)) + 4), abs=0.01)
    assert m.predict("p", a)[0] > 0.85         # the non-forgetting model remembers the old folds
