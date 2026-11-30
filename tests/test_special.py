import math

import numpy as np
import pytest
from scipy import special, stats

from mindreader.bayes.special import beta_ppf, betainc_reg, digamma, digamma_vec, log_beta, logsumexp


@pytest.mark.parametrize("x", [1e-3, 0.1, 0.5, 1.0, 2.5, 5.9, 6.0, 17.3, 250.0, 1e5])
def test_digamma_matches_scipy(x):
    assert digamma(x) == pytest.approx(special.digamma(x), rel=1e-12, abs=1e-12)


def test_digamma_vectorised():
    x = np.array([0.01, 0.7, 3.0, 9.0, 1234.5])
    assert np.allclose(digamma_vec(x), special.digamma(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (1, 1), (2, 5), (30, 4), (0.3, 12), (200, 300)])
def test_incomplete_beta_and_quantile(a, b):
    for x in [1e-6, 0.01, 0.2, 0.5, 0.77, 0.999]:
        assert betainc_reg(a, b, x) == pytest.approx(special.betainc(a, b, x), rel=1e-10, abs=1e-13)
    for q in [0.001, 0.05, 0.5, 0.95, 0.999]:
        assert beta_ppf(q, a, b) == pytest.approx(stats.beta.ppf(q, a, b), rel=1e-8, abs=1e-10)


def test_log_beta_and_logsumexp():
    assert log_beta(3.5, 7.25) == pytest.approx(special.betaln(3.5, 7.25), rel=1e-13)
    a = np.array([[1000.0, 1000.0], [-1e9, 0.0]])
    assert np.allclose(logsumexp(a, axis=1), [1000 + math.log(2), 0.0])
