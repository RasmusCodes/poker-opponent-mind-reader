import numpy as np
import pytest

from mindreader.experiments.exploratory_fixed_share import compare, draws, map_hmm, state_structure, thin_mask
from mindreader.hmm.contextual import ContextualHMM
from mindreader.models.evaluation import cluster_bootstrap_diff, cluster_bootstrap_ratio
from mindreader.sim.opponents import OpponentSpec
from mindreader.sim.sequences import build_libraries, sample_opponents


@pytest.fixture(scope="module")
def data():
    lib = build_libraries(n_hands=200, seed=5, states=["tight", "aggressive"])
    specs = [OpponentSpec(f"p{i}", ["tight", "aggressive"], duration=40.0) for i in range(8)]
    return lib, sample_opponents(lib, specs, 120, seed=6)


def test_map_hmm_takes_the_same_path_else_the_deepest_ancestor():
    src = ["a", "a|x", "a|x|1", "b"]
    theta = np.arange(2 * 4 * 6, dtype=float).reshape(2, 4, 6)
    hmm = {"pi": np.array([0.5, 0.5]), "A": np.eye(2), "theta": theta, "theta_pop": theta[0]}
    out, exact = map_hmm(src, hmm, ["a", "a|x", "a|x|1", "a|x|2", "a|y", "b", "b|z|3"])
    rows = [0, 1, 2, 1, 0, 3, 3]
    assert np.array_equal(out["theta"], theta[:, rows, :])
    assert np.array_equal(out["theta_pop"], theta[0][rows])
    assert exact == pytest.approx(4 / 7)


def test_thin_mask_keeps_whole_hands_and_nests(data):
    _, ds = data
    step_of = ds.steps()[0]
    big, small = thin_mask(ds, 0.4, 3), thin_mask(ds, 0.2, 3)
    size = np.bincount(step_of)
    for m in (big, small):
        kept = np.bincount(step_of, weights=m.astype(float))
        assert np.all((kept == 0) | (kept == size))              # a hand is kept or dropped as a whole
    assert np.all(big[small])                                    # same seed: the 20% sample lies inside the 40%
    share = np.unique(step_of[big]).size / (int(step_of[-1]) + 1)
    assert 0.3 < share < 0.5


def test_draws_are_the_library_resamples():
    rng = np.random.default_rng(0)
    cl = rng.integers(0, 12, 300)
    a, b = rng.normal(0.2, 1.0, 300), rng.normal(0.5, 1.0, 300)
    r = cluster_bootstrap_ratio(a, b, cl, 500, 7)
    d = draws(a, b, cl, 500, 7)
    d = d[np.isfinite(d)]
    assert [np.quantile(d, 0.025), np.quantile(d, 0.975)] == pytest.approx(r["ci95"])
    m = cluster_bootstrap_diff(a, np.zeros(300), cl, 500, 7)
    dm = draws(a, np.ones(300), cl, 500, 7)
    assert [np.quantile(dm, 0.025), np.quantile(dm, 0.975)] == pytest.approx(m["ci95"])


def test_compare_splits_the_gain_into_parts_that_add_up():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(10), 30)
    static = rng.uniform(0.5, 0.7, 300)
    fixed = static - 0.002 + rng.normal(0, 1e-3, 300)
    switching = fixed - 0.003 + rng.normal(0, 1e-3, 300)
    r = compare(static, fixed, switching, cl, 3)
    assert r["hybrid_minus_static"] == pytest.approx(r["fixed_minus_static"] + r["switching_minus_fixed"])
    assert r["share_fixed"] == pytest.approx(r["fixed_minus_static"] / r["hybrid_minus_static"])
    assert 0.3 < r["share_fixed"] < 0.5 and r["players"] == 10 and r["test_decisions"] == 300


def test_state_structure_is_all_between_players_when_states_cannot_change(data):
    lib, ds = data
    h = ContextualHMM(2, lib.tree, sticky=20.0, seed=0).fit(ds, n_iter=8, restarts=1)
    s = state_structure(h, ds)
    assert 0.0 <= s["between_player_share"] <= 1.0 + 1e-9
    assert s["players"] == len(np.unique(ds.player))
    h.A = np.eye(2)                                              # one state per player: no variation within players
    assert state_structure(h, ds)["between_player_share"] == pytest.approx(1.0)
