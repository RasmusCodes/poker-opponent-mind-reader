import numpy as np
import pytest

from mindreader.hmm.contextual import ContextualHMM
from mindreader.models import HMMModel, PopulationModel, StaticModel, summarise
from mindreader.sim.opponents import OpponentSpec
from mindreader.sim.sequences import build_libraries, sample_opponents, true_tables


@pytest.fixture(scope="module")
def lib():
    return build_libraries(n_hands=900, seed=3, states=["tight", "aggressive", "loose", "passive"])


def test_recovers_switching_states(lib):
    specs = [OpponentSpec(f"sw{i}", ["tight", "aggressive"], duration=80.0) for i in range(30)]
    train = sample_opponents(lib, specs, 600, seed=1)
    hmm = ContextualHMM(2, lib.tree, sticky=40.0, seed=0).fit(train, n_iter=40, restarts=2)
    gamma = hmm.smooth(train)
    step_of = train.steps()[0]
    true_state = np.zeros(gamma.shape[0], dtype=int)
    true_state[step_of] = train.state
    labels = np.unique(true_state)
    acc = max(np.mean((gamma.argmax(1) == 0) == (true_state == labels[0])),
              np.mean((gamma.argmax(1) == 1) == (true_state == labels[0])))
    assert acc > 0.8
    assert hmm.expected_duration().min() > 20          # learned persistence, true duration 80


def test_hmm_beats_static_when_states_switch(lib):
    specs = [OpponentSpec(f"sw{i}", ["tight", "loose"], duration=60.0) for i in range(40)]
    data = sample_opponents(lib, specs, 500, seed=2)
    train = data.subset(data.player < 25)
    test = data.subset(data.player >= 25)
    m_static = StaticModel(kappa=8.0).fit(train)
    m_hmm = HMMModel(2, sticky=30.0, fit_kwargs={"n_iter": 30, "restarts": 1}).fit(train)
    s1 = summarise(m_static.predict_all(test), test)
    s2 = summarise(m_hmm.predict_all(test), test)
    s0 = summarise(PopulationModel().fit(train).predict_all(test), test)
    assert s2["log_loss"] < min(s1["log_loss"], s0["log_loss"])
    assert s2["kl_to_truth"] < s1["kl_to_truth"]


def test_static_beats_population_for_stationary_players(lib):
    styles = ["tight", "loose", "aggressive", "passive"]
    specs = [OpponentSpec(f"s{i}", [styles[i % 4]]) for i in range(40)]
    data = sample_opponents(lib, specs, 500, seed=2)
    train, test = data.subset(data.player < 25), data.subset(data.player >= 25)
    s_static = summarise(StaticModel(kappa=8.0).fit(train).predict_all(test), test)
    s_pop = summarise(PopulationModel().fit(train).predict_all(test), test)
    assert s_static["log_loss"] < s_pop["log_loss"] - 0.01


def test_filter_is_causal(lib):
    specs = [OpponentSpec("a", ["tight", "aggressive"], duration=50.0)]
    data = sample_opponents(lib, specs, 300, seed=4)
    hmm = ContextualHMM(2, lib.tree, seed=0).fit(data, n_iter=10, restarts=1)
    full = hmm.filter(data)["pred"]
    cut = data.subset(np.arange(len(data)) < len(data) // 2)
    part = hmm.filter(cut)["pred"]
    assert np.allclose(full[: len(cut)], part)          # predictions never use later decisions


def test_true_tables_shape(lib):
    th, ph = true_tables(lib)
    assert th.shape[1] == len(lib.tree) and np.allclose(th[:, : 5].sum(-1), 1)
