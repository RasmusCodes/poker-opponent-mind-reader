import math

import numpy as np
import pytest

from mindreader.experiments.exploratory_real import hybrid_filter, hybrid_variants
from mindreader.experiments.replication_decomposition import verdicts
from mindreader.hmm.contextual import ContextualHMM
from mindreader.models import PopulationModel, StaticModel
from mindreader.models.evaluation import cluster_bootstrap_diff, cluster_bootstrap_ratio, cluster_robustness
from mindreader.sim.opponents import OpponentSpec
from mindreader.sim.sequences import build_libraries, sample_opponents


def test_cluster_bootstrap_ratio_known_answers_and_shared_resamples():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(12), 5)
    den = rng.normal(1.0, 0.3, 60)
    r = cluster_bootstrap_ratio(0.5 * den, den, cl, n_boot=500, seed=3)
    assert r["ratio"] == pytest.approx(0.5) and r["ci95"] == pytest.approx([0.5, 0.5])
    assert r["den_nonpositive_share"] == 0.0 and r["players"] == 12 and r["decisions"] == 60
    # with a denominator of 1 per decision the ratio is the decision-weighted mean, so the resamples must give
    # exactly the interval of cluster_bootstrap_diff for the same clusters and seed
    num = rng.normal(0.2, 1.0, 60)
    a = cluster_bootstrap_ratio(num, np.ones(60), cl, n_boot=500, seed=3)
    b = cluster_bootstrap_diff(num, np.zeros(60), cl, n_boot=500, seed=3)
    assert a["ratio"] == pytest.approx(b["mean_diff"]) and a["ci95"] == pytest.approx(b["ci95"])


def _summary(h7, share_ah, share_fx, fx_ci):
    return {"minus_static": {"switching": {"mean_diff": h7[0], "ci95": [h7[1], h7[2]]}},
            "share_of_gain": {"across_hands_only": {"ratio": share_ah[0], "ci95": [share_ah[1], share_ah[2]]},
                              "fixed_type": {"ratio": share_fx}},
            "switching_minus_fixed": {"mean_diff": sum(fx_ci) / 2, "ci95": list(fx_ci)}}


@pytest.mark.parametrize("h7, share_ah, share_fx, fx_ci, expected", [
    # the 1-6 July values: everything supported
    ((-0.0085, -0.0116, -0.0055), (0.92, 0.87, 0.95), 0.42, (-0.007, -0.003), ("supported",) * 3),
    # significant but below the practical bar: H8 and H9 are still evaluated
    ((-0.0015, -0.0025, -0.0005), (0.80, 0.70, 0.90), 0.60, (-0.002, 0.001),
     ("not supported", "not supported", "not supported")),
    # switching significant but more than half of the gain kept without it
    ((-0.0085, -0.0116, -0.0055), (0.92, 0.87, 0.95), 0.55, (-0.005, -0.001),
     ("supported", "supported", "not supported")),
    # no significant gain: the shares are not evaluable
    ((-0.0010, -0.0040, 0.0020), (0.30, 0.10, 0.45), 0.90, (0.001, 0.003),
     ("not supported", "not evaluable", "not evaluable")),
    ((0.0040, 0.0010, 0.0070), (0.92, 0.87, 0.95), 0.42, (-0.007, -0.003),
     ("opposite direction", "not evaluable", "not evaluable")),
    # earlier hands keep less than half, and the fixed type beats switching
    ((-0.0085, -0.0116, -0.0055), (0.30, 0.20, 0.45), 0.42, (0.001, 0.004),
     ("supported", "opposite direction", "opposite direction")),
])
def test_decomposition_decision_rules(h7, share_ah, share_fx, fx_ci, expected):
    v = verdicts(_summary(h7, share_ah, share_fx, fx_ci))
    assert (v["H7"], v["H8"], v["H9"]) == expected
    assert v["share_needing_switching"] == pytest.approx(1 - share_fx)


def test_cluster_robustness_known_answer():
    # players A: (-1, -1), B: (-2), C: (+1, +1, +1) -> per-player means -1, -2, +1; pooled mean -1/6
    a = np.array([-1.0, -1.0, -2.0, 1.0, 1.0, 1.0])
    r = cluster_robustness(a, np.zeros(6), np.array(["A", "A", "B", "C", "C", "C"]))
    assert r["players"] == 3 and r["players_a_better"] == 2
    assert r["sign_test_p"] == pytest.approx(1.0)                 # 2 of 3: 2 * (1 + 3) / 8
    assert r["leave_one_out_min"] == pytest.approx(-4 / 3)         # drop C: (-2 - 2) / 3
    assert r["leave_one_out_max"] == pytest.approx(0.25)           # drop A: (-2 + 3) / 4
    assert r["unweighted_mean_player_diff"] == pytest.approx(-2 / 3)
    # ten players who all favour a: exact two-sided sign test 2 / 2^10
    r10 = cluster_robustness(-np.ones(10), np.zeros(10), np.arange(10))
    assert r10["sign_test_p"] == pytest.approx(2 / 2 ** 10)
    assert r10["sign_test_p"] == pytest.approx(2 * math.comb(10, 0) / 1024)


@pytest.fixture(scope="module")
def setup():
    lib = build_libraries(n_hands=200, seed=5, states=["tight", "aggressive"])
    specs = [OpponentSpec(f"p{i}", ["tight", "aggressive"], duration=40.0) for i in range(8)]
    data = sample_opponents(lib, specs, 120, seed=6)
    hmm = ContextualHMM(2, lib.tree, sticky=20.0, seed=0).fit(data, n_iter=8, restarts=1)
    h = {"pi": hmm.pi, "A": hmm.A, "theta": hmm.theta}
    p_static = StaticModel(kappa=8.0).fit(data).predict_all(data)
    p_pop = PopulationModel().fit(data).predict_all(data)
    return data, h, p_static, p_pop


def test_rho_zero_is_the_static_model(setup):
    data, h, p_static, p_pop = setup
    for hv, within in hybrid_variants(h).values():
        assert np.allclose(hybrid_filter(data, p_static, p_pop, hv, 0.0, within_hand=within), p_static)


def test_variants_are_causal_and_frozen_belief_differs_only_within_hands(setup):
    data, h, p_static, p_pop = setup
    cut = data.subset(np.arange(len(data)) < len(data) // 2)
    for hv, within in hybrid_variants(h).values():
        full = hybrid_filter(data, p_static, p_pop, hv, 0.5, within_hand=within)
        part = hybrid_filter(cut, p_static[: len(cut)], p_pop[: len(cut)], hv, 0.5, within_hand=within)
        assert np.allclose(full[: len(cut)], part)                 # never uses later decisions
        assert np.allclose(full.sum(axis=1), 1.0)
    step_of = data.steps()[0]
    first = np.ones(len(data), dtype=bool)
    first[1:] = step_of[1:] != step_of[:-1]
    live = hybrid_filter(data, p_static, p_pop, h, 0.5, within_hand=True)
    frozen = hybrid_filter(data, p_static, p_pop, h, 0.5, within_hand=False)
    assert np.allclose(live[first], frozen[first])                 # same belief at the start of every hand
    assert not np.allclose(live[~first], frozen[~first])           # later decisions in a hand differ
