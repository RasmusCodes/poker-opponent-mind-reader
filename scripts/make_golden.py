"""Write web/tests/golden.json: reference values from the Python engine for the TypeScript port's parity tests.

    python scripts/make_golden.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import special, stats

from mindreader.bayes.beta_binomial import Beta
from mindreader.bayes.hierarchical import ContextTree, PlayerContextModel, smooth_tree
from mindreader.decision.river_game import bayes_call, evpi
from mindreader.hmm.categorical import CategoricalHMM
from mindreader.hmm.contextual import ContextualHMM
from mindreader.hmm.core import posteriors, viterbi
from mindreader.sim.opponents import OpponentSpec
from mindreader.sim.sequences import build_libraries, sample_opponents

OUT = Path(__file__).resolve().parents[1] / "web" / "tests" / "golden.json"


def main():
    rng = np.random.default_rng(42)
    g = {}
    xs = [0.1, 0.5, 1.0, 2.5, 7.3, 30.0, 123.4]
    g["lgamma"] = [[x, math.lgamma(x)] for x in xs]
    g["digamma"] = [[x, float(special.digamma(x))] for x in xs]
    g["betainc"] = [[a, b, x, float(special.betainc(a, b, x))] for a, b in ((0.5, 0.5), (2, 5), (30, 4), (1.5, 12)) for x in (0.01, 0.3, 0.77)]
    g["betappf"] = [[a, b, q, float(stats.beta.ppf(q, a, b))] for a, b in ((0.5, 0.5), (2, 5), (30, 4), (200, 300)) for q in (0.05, 0.5, 0.95)]
    K, T = 3, 9
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K) * 2, size=K)
    B = rng.uniform(0.05, 1.0, size=(T, K))
    gamma, xi, ll = posteriors(pi, A, np.log(B))
    path, best = viterbi(np.log(pi), np.log(A), np.log(B))
    g["hmm"] = {"pi": pi.tolist(), "A": A.tolist(), "B": B.tolist(), "gamma": gamma.tolist(), "xi": xi.tolist(),
                "loglik": ll, "path": path.tolist(), "best": best}
    m = CategoricalHMM(2, 3, seed=3).init_random()
    obs = rng.integers(0, 3, size=40)
    init = {"pi": m.pi.tolist(), "A": m.A.tolist(), "E": m.B.tolist()}
    ll0 = m.em_step([obs])
    g["baum_welch"] = {"init": init, "obs": obs.tolist(), "loglik": ll0, "pi": m.pi.tolist(), "A": m.A.tolist(), "E": m.B.tolist()}

    lib = build_libraries(n_hands=150, seed=9, states=["tight", "aggressive", "loose"])
    ds = sample_opponents(lib, [OpponentSpec("p", ["tight", "aggressive"], duration=20.0)], 60, seed=5, strength="all")
    tree = lib.tree
    C = len(tree)
    counts = rng.integers(0, 20, size=(C, 6)).astype(float)
    theta_pop = smooth_tree(counts, tree, kappa=6.0, root_kappa=1.0)
    h = ContextualHMM(3, tree, seed=1)
    h.theta_pop = theta_pop
    h.phi_pop = np.full((5, 3), 1 / 3)
    h.pi = rng.dirichlet(np.ones(3))
    h.A = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
    h.theta = smooth_tree(rng.integers(0, 15, size=(3, C, 6)).astype(float), tree, kappa=4.0, root_kappa=2.0, base=theta_pop[:5])
    h.phi = rng.dirichlet(np.ones(3), size=(3, 5))
    out = h.filter(ds)
    # the static model, normalised over each family's legal actions (as the browser does)
    statics = {}
    for lam in (1.0, 0.9):
        pm = PlayerContextModel(tree, theta_pop, kappa=8.0, forgetting=lam)
        preds, prev = [], -1
        for d in range(len(ds)):
            if ds.hand[d] != prev:
                pm.start_hand(0)
                prev = ds.hand[d]
            preds.append(pm.predict(0, int(ds.leaf[d])).tolist())
            pm.observe(0, int(ds.leaf[d]), int(ds.action[d]))
        statics[str(lam)] = preds
    g["contextual"] = {"tree": tree.to_json(), "theta_pop": theta_pop.tolist(), "hmm": {"pi": h.pi.tolist(), "A": h.A.tolist(),
                       "theta": h.theta.tolist(), "phi": h.phi.tolist()},
                       "decisions": [{"hand": int(ds.hand[d]), "leaf": int(ds.leaf[d]), "action": int(ds.action[d]),
                                      "family": int(ds.family[d]), "bucket": int(ds.bucket[d])} for d in range(len(ds))],
                       "pred": out["pred"].tolist(), "post": out["post"].tolist(), "static": statics}
    post = Beta(3.5, 6.0)
    g["river"] = {"a": post.a, "b": post.b, "pot": 10.0, "bet": 7.5, "evpi": evpi(post, 10.0, 7.5), **bayes_call(post, 10.0, 7.5)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(g), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
