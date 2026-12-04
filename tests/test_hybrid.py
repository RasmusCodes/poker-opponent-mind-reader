import math

import numpy as np
import pytest

from mindreader.experiments.exploratory_real import hybrid_filter, hybrid_variants
from mindreader.hmm.contextual import ContextualHMM
from mindreader.models import PopulationModel, StaticModel
from mindreader.models.evaluation import cluster_robustness
from mindreader.sim.opponents import OpponentSpec
from mindreader.sim.sequences import build_libraries, sample_opponents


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
