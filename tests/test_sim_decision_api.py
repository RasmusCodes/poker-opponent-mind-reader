import json

import numpy as np
import pytest

from mindreader.bayes.beta_binomial import Beta
from mindreader.decision import BaselineAgent, ExploitAgent, PopulationPredictor, bayes_call, evpi, mdf, price
from mindreader.decision.river_game import decision_regret_curve
from mindreader.poker.context import FAMILY_LEGAL
from mindreader.sim import ARCHETYPES, OpponentAgent, action_probs, make_opponent, play_match, to_decisions
from mindreader.sim.opponents import transition_matrix


def test_policy_probabilities_are_valid_for_every_family():
    rng = np.random.default_rng(0)
    for style in ARCHETYPES.values():
        for fam in range(5):
            for _ in range(20):
                p = action_probs(style, fam, rng.random(), rng.uniform(0.1, 0.45), bool(rng.integers(2)), FAMILY_LEGAL[fam])
                assert p.sum() == pytest.approx(1.0)
                assert np.all(p[~FAMILY_LEGAL[fam]] == 0) and np.all(p >= 0)


def test_tight_folds_more_than_loose_preflop():
    t = np.mean([action_probs(ARCHETYPES["tight"], 0, h)[0] for h in np.linspace(0, 1, 101)])
    l = np.mean([action_probs(ARCHETYPES["loose"], 0, h)[0] for h in np.linspace(0, 1, 101)])
    assert t > l + 0.2


def test_transition_matrix_and_durations():
    A = transition_matrix(["tight", "loose", "passive"], 50.0)
    assert np.allclose(A.sum(axis=1), 1) and A[0, 0] == pytest.approx(0.98)
    assert np.allclose(transition_matrix(["tight"], 50.0), [[1.0]])


def test_match_is_deterministic_and_chips_are_conserved():
    def run():
        v = OpponentAgent(make_opponent("fast_switcher", seed=4))
        return play_match(BaselineAgent(seed=1), v, 120, seed=9)
    h1, n1 = run()
    h2, n2 = run()
    assert np.array_equal(n1, n2)
    for h in h1:
        assert sum(h.meta["net"]) == pytest.approx(0.0, abs=1e-9)     # heads-up, no rake: zero-sum
        to_decisions(h)                                               # replay agrees with the simulator's log


def test_exploit_agent_runs_and_uses_predictions():
    from mindreader.sim.sequences import build_libraries, sample_opponents
    from mindreader.models import PopulationModel
    lib = build_libraries(n_hands=120, seed=2, states=["tight", "loose"])
    train = sample_opponents(lib, [make_opponent("stationary_loose").spec], 200, seed=1)
    pop = PopulationModel().fit(train)
    phi = np.full((5, 3), 1 / 3)
    hero = ExploitAgent(PopulationPredictor(lib.tree, pop.theta, phi), seed=3)
    _, nets = play_match(hero, OpponentAgent(make_opponent("stationary_tight", seed=5)), 80, seed=6)
    assert np.isfinite(nets).all()


def test_river_game_formulas():
    assert price(10, 7.5) == pytest.approx(7.5 / 25)
    assert mdf(10, 10) == pytest.approx(0.5)
    r = bayes_call(Beta(3, 7), 10, 5)
    assert r["call"] == (0.3 > 5 / 20)
    assert evpi(Beta(30, 70), 10, 5) >= 0
    # a prior on the wrong side of the threshold (mean 0.1 < 0.25) costs the full EV at n = 0; data fix it
    curve = decision_regret_curve(0.4, 10, 5, [0, 50], Beta(1, 9), reps=500, seed=1)
    assert curve["bayes_regret"][0] == pytest.approx(0.4 * 20 - 5)
    assert curve["bayes_regret"][1] < 0.2 * curve["bayes_regret"][0]


def test_api_health_and_analyze():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from mindreader.api.server import create_app
    from tests.test_importers import PS
    c = TestClient(create_app())
    h = c.get("/api/health").json()
    assert h["status"] == "ok" and len(h["actions"]) == 6
    out = c.post("/api/analyze", json={"text": PS, "format": "pokerstars"}).json()
    assert out["hands"] == 1 and out["decisions"] == 6
    carol = [p for p in out["profiles"] if p["player"] == "carol"][0]
    assert carol["tendencies"]["raise_first_in"]["opportunities"] == 1
