import numpy as np
import pytest

from mindreader.hmm import CategoricalHMM, brute_force, forward_log, backward_log, posteriors, viterbi
from mindreader.hmm.core import batch_posteriors, forward


def random_hmm(K=3, T=6, seed=0):
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K) * 2, size=K)
    B = rng.uniform(0.05, 1.0, size=(T, K))
    return pi, A, B


@pytest.mark.parametrize("seed", range(5))
def test_forward_backward_equals_enumeration(seed):
    pi, A, B = random_hmm(seed=seed)
    ll_bf, gamma_bf, path_bf, best_bf = brute_force(pi, A, B)
    gamma, xi, ll = posteriors(pi, A, np.log(B))
    assert ll == pytest.approx(ll_bf, rel=1e-12)
    assert np.allclose(gamma, gamma_bf, atol=1e-12)
    la, ll2 = forward_log(np.log(pi), np.log(A), np.log(B))
    assert ll2 == pytest.approx(ll_bf, rel=1e-12)
    lb = backward_log(np.log(A), np.log(B))
    g2 = np.exp(la + lb - ll2)
    assert np.allclose(g2, gamma_bf, atol=1e-10)
    path, best = viterbi(np.log(pi), np.log(A), np.log(B))
    assert np.array_equal(path, path_bf)
    assert best == pytest.approx(best_bf, rel=1e-12)


def test_xi_sums_are_consistent():
    pi, A, B = random_hmm(K=4, T=9, seed=11)
    gamma, xi, _ = posteriors(pi, A, np.log(B))
    # Σ_j ξ_t(i, j) summed over t equals Σ_{t<T} γ_t(i)
    assert np.allclose(xi.sum(axis=1), gamma[:-1].sum(axis=0))
    assert xi.sum() == pytest.approx(len(B) - 1)


def test_scaling_survives_long_sequences():
    rng = np.random.default_rng(0)
    pi, A, _ = random_hmm(K=3, T=2)
    logB = np.log(rng.uniform(1e-4, 1e-3, size=(20000, 3)))
    gamma, xi, ll = posteriors(pi, A, logB)
    la, ll2 = forward_log(np.log(pi), np.log(A), logB)
    assert np.isfinite(ll) and ll == pytest.approx(ll2, rel=1e-10)
    assert np.allclose(gamma.sum(axis=1), 1.0)


def test_batch_posteriors_match_single():
    rng = np.random.default_rng(5)
    pi, A, _ = random_hmm(K=3, T=2, seed=5)
    seqs = [np.log(rng.uniform(0.01, 1, size=(L, 3))) for L in [1, 2, 7, 30, 30, 4, 100]]
    gammas, xi_tot, pi_c, lls = batch_posteriors(pi, A, seqs, chunk=3)
    xi_ref = np.zeros((3, 3))
    for s, g, l in zip(seqs, gammas, lls):
        g_ref, xi, l_ref = posteriors(pi, A, s)
        assert np.allclose(g, g_ref, atol=1e-12)
        assert l == pytest.approx(l_ref, rel=1e-12)
        xi_ref += xi
    assert np.allclose(xi_tot, xi_ref, atol=1e-10)


def test_baum_welch_monotone_and_matches_hmmlearn():
    hmmlearn = pytest.importorskip("hmmlearn.hmm")
    true = CategoricalHMM(2, 3, seed=1)
    true.pi = np.array([0.6, 0.4])
    true.A = np.array([[0.95, 0.05], [0.1, 0.9]])
    true.B = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    rng = np.random.default_rng(2)
    X, lengths = [], []
    for _ in range(5):
        o, _ = true.sample(300, rng)
        X.append(o)
        lengths.append(len(o))
    X = np.concatenate(X)
    mine = CategoricalHMM(2, 3, seed=7).init_random()
    ref = hmmlearn.CategoricalHMM(n_components=2, n_iter=1, init_params="", params="ste", tol=0.0)
    ref.n_features = 3
    ref.startprob_, ref.transmat_, ref.emissionprob_ = mine.pi.copy(), mine.A.copy(), mine.B.copy()
    seqs = mine._split(X, lengths)
    prev = -np.inf
    for _ in range(25):
        ll = mine.em_step(seqs)
        assert ll >= prev - 1e-9            # EM never decreases the likelihood
        prev = ll
        ref.fit(X.reshape(-1, 1), lengths)
        assert np.allclose(mine.pi, ref.startprob_, atol=1e-8)
        assert np.allclose(mine.A, ref.transmat_, atol=1e-8)
        assert np.allclose(mine.B, ref.emissionprob_, atol=1e-8)
    assert mine.score(X, lengths) == pytest.approx(ref.score(X.reshape(-1, 1), lengths), rel=1e-9)
    # recovered emissions close to the truth (up to label order)
    B = mine.B if mine.B[0, 0] > mine.B[1, 0] else mine.B[::-1]
    assert np.allclose(B, true.B, atol=0.08)
