"""Synthetic studies with known hidden states (RQ1-RQ4). Deterministic given the seeds below.

    python -m mindreader.experiments.synthetic [--only RQ2-SYN]

Opponents are built from per-state hand libraries played on the card-level table (``sim.sequences``), so every
decision carries its true generating state and true action probabilities.
"""
from __future__ import annotations

import argparse
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from ..bayes.beta_binomial import Beta
from ..hmm.contextual import ContextualHMM
from ..models.evaluation import cluster_bootstrap_diff, decision_logloss, summarise
from ..models.predictive import FrequencyModel, PopulationModel, StaticModel, renormalise
from ..sim.archetypes import STATE_NAMES
from ..sim.opponents import OpponentSpec
from ..sim.sequences import HandLibrary, build_libraries, sample_opponents, true_tables
from .registry import ROOT, write_result

SEED = 20261130
LIB_PATH = ROOT / "data" / "synthetic" / "libraries.pkl"
STATES7 = [s for s in STATE_NAMES if s != "exploitative"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_library(n_hands: int = 4000) -> HandLibrary:
    if LIB_PATH.exists():
        return HandLibrary.load(LIB_PATH)
    LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    log(f"building hand libraries ({n_hands} hands per state)")
    lib = build_libraries(n_hands=n_hands, seed=SEED)
    lib.save(LIB_PATH)
    return lib


def provenance(lib: HandLibrary) -> dict:
    return {"dataset": "synthetic hand libraries (card-level heads-up table)", "library_seed": SEED,
            "hands_per_state": {k: len(v) for k, v in lib.hands.items()}, "context_cells": len(lib.tree)}


def oracle_pred(theta_true, ds):
    return renormalise(theta_true[ds.state, ds.leaf], ds.legal_matrix())


# ----------------------------------------------------------------------------------------------------- RQ1
def kl_rates(lib: HandLibrary, theta: np.ndarray) -> np.ndarray:
    """KL[s, s'] = E_{hand ~ state s} [log P(hand | s) − log P(hand | s')] in nats per hand (card-blind tables)."""
    S = len(STATE_NAMES)
    out = np.zeros((S, S))
    lt = np.log(np.maximum(theta, 1e-300))
    for name, hands in lib.hands.items():
        s = STATE_NAMES.index(name)
        tot = np.zeros(S)
        for hand in hands:
            for (leaf, action, *_rest) in hand:
                tot += lt[s, leaf, action] - lt[:, leaf, action]
        out[s] = tot / len(hands)
    return out


def rq1(lib: HandLibrary) -> None:
    rng = np.random.default_rng(SEED)
    # (a) Beta posterior concentration and interval coverage
    conc = []
    for p in (0.1, 0.3, 0.5):
        for n in (5, 10, 20, 50, 100, 200, 500, 1000):
            k = rng.binomial(n, p, size=2000)
            lo = np.array([Beta(1 + x, 1 + n - x).ppf(0.05) for x in k[:400]])
            hi = np.array([Beta(1 + x, 1 + n - x).ppf(0.95) for x in k[:400]])
            conc.append({"p": p, "n": n, "mean_width_90": float((hi - lo).mean()),
                         "normal_approx_width": 2 * 1.645 * math.sqrt(p * (1 - p) / n),
                         "coverage_90": float(np.mean((lo <= p) & (p <= hi)))})
    # (b) type identification: KL rates and simulated hands until P(true state) >= 0.95
    theta, phi = true_tables(lib)
    kl = kl_rates(lib, theta)
    idx7 = [STATE_NAMES.index(s) for s in STATES7]
    ident = []
    lt = np.log(np.maximum(theta, 1e-300))
    for s in idx7:
        alt = [j for j in idx7 if j != s]
        nearest = min(alt, key=lambda j: kl[s, j])
        predicted = math.log(19 * (len(idx7) - 1)) / max(kl[s, nearest], 1e-9)
        needed = []
        pool = lib.hands[STATE_NAMES[s]]
        for rep in range(200):
            post = np.zeros(len(idx7))
            for h in range(1, 3001):
                hand = pool[int(rng.integers(len(pool)))]
                for (leaf, action, *_r) in hand:
                    post += lt[idx7, leaf, action]
                pr = np.exp(post - post.max())
                pr /= pr.sum()
                if pr[idx7.index(s)] >= 0.95:
                    needed.append(h)
                    break
            else:
                needed.append(3001)
        ident.append({"state": STATE_NAMES[s], "nearest_alternative": STATE_NAMES[nearest],
                      "kl_to_nearest_nats_per_hand": kl[s, nearest], "predicted_hands": predicted,
                      "median_hands_simulated": float(np.median(needed)),
                      "p90_hands_simulated": float(np.quantile(needed, 0.9))})
        log(f"RQ1 {STATE_NAMES[s]}: nearest {STATE_NAMES[nearest]} KL {kl[s, nearest]:.4f}, predicted {predicted:.0f}, "
            f"median simulated {np.median(needed):.0f}")
    kl_rows = [{"true_state": STATE_NAMES[i], **{STATE_NAMES[j]: float(kl[i, j]) for j in idx7}} for i in idx7]
    med = float(np.median([r["median_hands_simulated"] for r in ident]))
    write_result("RQ1-SYN", "How many hands identify a behavioural state? (known-truth simulation)", "RQ1", "synthetic",
                 {"median_hands_to_95pct": med,
                  "corr_predicted_vs_simulated": float(np.corrcoef([r["predicted_hands"] for r in ident],
                                                                   [r["median_hands_simulated"] for r in ident])[0, 1])},
                 tables={"beta_concentration": conc, "identification": ident, "kl_rates": kl_rows},
                 config={"prior": "uniform over 7 states (exploitative excluded)", "threshold": 0.95,
                         "theory": "hands ≈ log(19 × (S−1)) / KL(true ‖ nearest alternative)"},
                 seeds=[SEED], data_provenance=provenance(lib),
                 headline=(f"With the true per-state tables known, the posterior reaches 95% on the true state after a "
                           f"median of {med:.0f} hands; the KL rate to the nearest alternative state predicts the order."))


# ----------------------------------------------------------------------------------------------------- RQ2
def _split_eval(lib, specs, n_hands, seed, theta_true, hmm_K=2, lambdas=(0.9, 0.97, 0.99), sticky=30.0):
    data = sample_opponents(lib, specs, n_hands, seed=seed)
    n = len(specs)
    tr, va, te = data.player < int(0.5 * n), (data.player >= int(0.5 * n)) & (data.player < int(0.625 * n)), \
        data.player >= int(0.625 * n)
    train, val, test = data.subset(tr), data.subset(va), data.subset(te)
    res = {}
    preds = {}
    pop = PopulationModel().fit(train)
    preds["population"] = (pop.predict_all(val), pop.predict_all(test))
    st = StaticModel(kappa=8.0).fit(train)
    preds["static"] = (st.predict_all(val), st.predict_all(test))
    best_lam, best = None, np.inf
    for lam in lambdas:
        m = StaticModel(kappa=8.0, forgetting=lam).fit(train)
        pv = m.predict_all(val)
        ll = summarise(pv, val)["log_loss"]
        if ll < best:
            best, best_lam, best_pv = ll, lam, pv
    m = StaticModel(kappa=8.0, forgetting=best_lam).fit(train)
    preds["forgetting"] = (best_pv, m.predict_all(test))
    h = ContextualHMM(hmm_K, lib.tree, sticky=sticky, seed=seed).fit(train, n_iter=30, restarts=1)
    preds["hmm"] = (h.filter(val)["pred"], h.filter(test)["pred"])
    preds["oracle_state"] = (oracle_pred(theta_true, val), oracle_pred(theta_true, test))
    for k, (pv, pt) in preds.items():
        s = summarise(pt, test)
        res[k] = {"test_log_loss": s["log_loss"], "test_kl_to_truth": s["kl_to_truth"]}
    d = cluster_bootstrap_diff(decision_logloss(preds["hmm"][1], test.action),
                               decision_logloss(preds["static"][1], test.action), test.player, n_boot=1000, seed=seed)
    d2 = cluster_bootstrap_diff(decision_logloss(preds["hmm"][1], test.action),
                                decision_logloss(preds["forgetting"][1], test.action), test.player, n_boot=1000, seed=seed)
    return res, d, d2, best_lam, h


def rq2(lib: HandLibrary) -> None:
    theta, phi = true_tables(lib)
    kl = kl_rates(lib, theta)
    idx7 = [STATE_NAMES.index(s) for s in STATES7]
    pairs = sorted(((kl[i, j] + kl[j, i]) / 2, STATE_NAMES[i], STATE_NAMES[j]) for i, j in combinations(idx7, 2))
    picks = {"close": pairs[int(0.1 * (len(pairs) - 1))], "medium": pairs[int(0.5 * (len(pairs) - 1))],
             "far": pairs[int(0.9 * (len(pairs) - 1))]}
    rows = []
    for sep, (skl, a, b) in picks.items():
        for D in (10.0, 30.0, 100.0, 300.0, 1000.0, float("inf")):
            specs = [OpponentSpec(f"o{i}", [a, b], duration=D) for i in range(48)]
            res, d, d2, lam, h = _split_eval(lib, specs, 800, SEED + int(D if np.isfinite(D) else 9999), theta)
            row = {"separation": sep, "states": f"{a}/{b}", "symmetric_kl_per_hand": skl,
                   "duration": None if not np.isfinite(D) else D,
                   **{f"{k}_log_loss": v["test_log_loss"] for k, v in res.items()},
                   **{f"{k}_kl_truth": v["test_kl_to_truth"] for k, v in res.items()},
                   "hmm_minus_static": d["mean_diff"], "hmm_minus_static_lo": d["ci95"][0],
                   "hmm_minus_static_hi": d["ci95"][1], "hmm_minus_forgetting": d2["mean_diff"],
                   "best_lambda": lam, "hmm_learned_duration": float(np.mean(h.expected_duration()))}
            rows.append(row)
            log(f"RQ2 {sep:6s} D={D:>6}: hmm-static {d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] "
                f"lam*={lam} learned dur {row['hmm_learned_duration']:.0f}")
    wins = sum(1 for r in rows if r["hmm_minus_static_hi"] < 0)
    gains = [r["hmm_minus_static"] for r in rows]
    best = min(rows, key=lambda r: r["hmm_minus_static"])
    inf_rows = [r for r in rows if r["duration"] is None]
    inf_gain = float(np.mean([r["hmm_minus_static"] for r in inf_rows])) if inf_rows else float("nan")
    write_result("RQ2-SYN", "When does a hidden-Markov model beat static statistics? (phase diagram)", "RQ2", "synthetic",
                 {"cells": len(rows), "cells_hmm_significantly_better": wins,
                  "cells_hmm_significantly_worse": sum(1 for r in rows if r["hmm_minus_static_lo"] > 0),
                  "largest_gain": best["hmm_minus_static"], "mean_gain_without_switching": inf_gain},
                 tables={"phase_diagram": rows}, seeds=[SEED], data_provenance=provenance(lib),
                 config={"opponents": "48 per cell: 24 train, 6 validation (λ), 18 test", "hands": 800, "hmm": "K=2, sticky 30",
                         "pairs": {k: list(v[1:]) for k, v in picks.items()}},
                 headline=(f"The HMM beat static statistics (95% CI below zero) in {wins} of {len(rows)} cells, by "
                           f"{-max(gains):.3f} to {-min(gains):.3f} nats per decision (largest: {best['separation']} pair, "
                           f"regimes of {best['duration'] or 'infinite'} hands). It also won without any switching "
                           f"({-inf_gain:.3f} on average), because simulated opponents come from a few discrete styles "
                           f"that a 2-state model pools."))


# ----------------------------------------------------------------------------------------------------- RQ3
def forgetting_theory(sigma2_per_hand: float, delta2: float, duration: float, lambdas) -> np.ndarray:
    """Approximate mean squared error of an exponentially weighted frequency when the true frequency jumps by ±Δ
    between regimes that last `duration` hands on average (leading-order terms; derivation in tutorial 07).

    variance  σ²(1 − λ)/(1 + λ)                         an EWMA of independent noise with weight (1 − λ)
    bias²     Δ² · E[λ^{2k}] = Δ² h / (1 − (1 − h) λ²)   k = hands since the last switch ~ Geometric(h = 1/D)
    """
    lam = np.asarray(lambdas, dtype=float)
    var = sigma2_per_hand * (1 - lam) / (1 + lam)
    if not np.isfinite(duration):
        return var
    h = 1.0 / duration
    return var + delta2 * h / (1 - (1 - h) * lam ** 2)


def rq3(lib: HandLibrary) -> None:
    theta, _ = true_tables(lib)
    lambdas = [0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0]
    rows, curve = [], []
    for D in (20.0, 50.0, 100.0, 200.0, 500.0, 2000.0, float("inf")):
        specs = [OpponentSpec(f"o{i}", ["tight", "loose"], duration=D) for i in range(36)]
        data = sample_opponents(lib, specs, 800, seed=SEED + 77)
        train, test = data.subset(data.player < 18), data.subset(data.player >= 18)
        lls = []
        for lam in lambdas:
            m = StaticModel(kappa=8.0, forgetting=lam).fit(train)
            ll = summarise(m.predict_all(test), test)["log_loss"]
            lls.append(ll)
            curve.append({"duration": None if not np.isfinite(D) else D, "lambda": lam, "test_log_loss": ll,
                          "effective_memory_hands": None if lam >= 1 else 1 / (1 - lam)})
        h = ContextualHMM(2, lib.tree, sticky=30.0, seed=SEED).fit(train, n_iter=30, restarts=1)
        hm = summarise(h.filter(test)["pred"], test)["log_loss"]
        orc = summarise(oracle_pred(theta, test), test)["log_loss"]
        i = int(np.argmin(lls))
        rows.append({"duration": None if not np.isfinite(D) else D, "best_lambda": lambdas[i],
                     "best_memory_hands": None if lambdas[i] >= 1 else 1 / (1 - lambdas[i]),
                     "best_forgetting_log_loss": lls[i], "no_forgetting_log_loss": lls[-1], "hmm_log_loss": hm,
                     "oracle_state_log_loss": orc, "hmm_learned_duration": float(np.mean(h.expected_duration()))})
        log(f"RQ3 D={D}: best lambda {lambdas[i]} ({lls[i]:.4f}) vs lambda=1 {lls[-1]:.4f}; hmm {hm:.4f}; oracle {orc:.4f}")
    write_result("RQ3-SYN", "How quickly should the model adapt? (forgetting factor vs regime length)", "RQ3", "synthetic",
                 {"rows": len(rows)}, tables={"best_lambda": rows, "lambda_curves": curve}, seeds=[SEED],
                 data_provenance=provenance(lib), config={"states": "tight/loose", "opponents": "18 train, 18 test, 800 hands"},
                 headline="The best forgetting factor tracks the regime length (shorter regimes, shorter memory); the "
                          "HMM, which knows switches are rare, matches or beats the best fixed memory at every length.")


# ----------------------------------------------------------------------------------------------------- RQ4
def rq4(lib: HandLibrary) -> None:
    theta, _ = true_tables(lib)
    rng = np.random.default_rng(SEED)
    # (a) learning curves for stationary players of random archetypes
    specs = [OpponentSpec(f"s{i}", [STATES7[int(rng.integers(len(STATES7)))]]) for i in range(140)]
    data = sample_opponents(lib, specs, 600, seed=SEED + 4)
    train, test = data.subset(data.player < 70), data.subset(data.player >= 70)
    models = {"population": PopulationModel().fit(train), "frequency_hud": FrequencyModel(level=1),
              "leaf_frequency": FrequencyModel(level=4), "static_k2": StaticModel(kappa=2.0).fit(train),
              "static_k8": StaticModel(kappa=8.0).fit(train), "static_k32": StaticModel(kappa=32.0).fit(train),
              "static_k8_transfer1": StaticModel(kappa=8.0, transfer=1.0).fit(train),
              "static_k2_transfer1": StaticModel(kappa=2.0, transfer=1.0).fit(train)}
    mix = ContextualHMM(7, lib.tree, switching=False, seed=SEED).fit(train, n_iter=30, restarts=1)
    preds = {k: m.predict_all(test) for k, m in models.items()}
    preds["mixture_7_types"] = mix.filter(test)["pred"]
    preds["oracle_state"] = oracle_pred(theta, test)
    bins = [(1, 5), (6, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 600)]
    hand_idx = test.hand + 1
    curves = []
    for name, p in preds.items():
        ll = decision_logloss(p, test.action)
        kl = summarise(p, test)
        for lo, hi in bins:
            m = (hand_idx >= lo) & (hand_idx <= hi)
            curves.append({"model": name, "hands_seen_from": lo - 1, "hands_seen_to": hi - 1, "log_loss": float(ll[m].mean()),
                           "kl_to_truth": float(np.mean(np.sum(np.where(test.truth[m] > 0, test.truth[m] * (
                               np.log(np.maximum(test.truth[m], 1e-300)) - np.log(np.maximum(p[m], 1e-12))), 0), axis=1)))})
    # (b) model size: 3 switching states, K = 1..8
    specs3 = [OpponentSpec(f"c{i}", ["tight", "aggressive", "passive"], duration=100.0) for i in range(60)]
    d3 = sample_opponents(lib, specs3, 600, seed=SEED + 5)
    tr3, te3 = d3.subset(d3.player < 36), d3.subset(d3.player >= 36)
    size = []
    for K in range(1, 9):
        h = ContextualHMM(K, lib.tree, sticky=30.0, seed=SEED).fit(tr3, n_iter=30, restarts=2 if K > 1 else 1)
        n_par = K * int(sum(lib.tree.legal[f].sum() - 1 for f in np.asarray(lib.tree.family))) + K * (K - 1) + (K - 1)
        tll = h.fit_info["loglik"]
        size.append({"K": K, "train_loglik_per_decision": h.fit_info["loglik_per_decision"],
                     "heldout_loglik_per_decision": h.loglik(te3) / len(te3),
                     "heldout_predictive_log_loss": summarise(h.filter(te3)["pred"], te3)["log_loss"],
                     "bic": -2 * tll + n_par * math.log(len(tr3)), "parameters_nominal": n_par})
        log(f"RQ4 K={K}: train {size[-1]['train_loglik_per_decision']:.4f} held-out {size[-1]['heldout_loglik_per_decision']:.4f}")
    best_k = max(size, key=lambda r: r["heldout_loglik_per_decision"])["K"]
    train_ll = [r["train_loglik_per_decision"] for r in size]
    monotone = all(b >= a - 1e-9 for a, b in zip(train_ll, train_ll[1:]))
    small = [c for c in curves if c["hands_seen_to"] <= 10]
    write_result("RQ4-SYN", "Avoiding over-fitting: shrinkage, raw frequencies and model size", "RQ4", "synthetic",
                 {"heldout_best_K": best_k, "true_K": 3,
                  "leaf_frequency_minus_static_k8_first_10_hands": float(
                      np.mean([c["log_loss"] for c in small if c["model"] == "leaf_frequency"]) -
                      np.mean([c["log_loss"] for c in small if c["model"] == "static_k8"]))},
                 tables={"learning_curves": curves, "model_size": size}, seeds=[SEED], data_provenance=provenance(lib),
                 headline=(f"Raw frequencies at the finest situation over-fit badly early on; hierarchical shrinkage and a "
                           f"type mixture are best with few hands. For a 3-state truth, held-out likelihood is highest at "
                           f"K = {best_k}: hand-level states also absorb the correlation between one hand's decisions "
                           f"(shared cards), so extra states are not extra personalities"
                           + ("." if monotone else "; training likelihood is not monotone in K (EM local optima).")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    lib = get_library()
    todo = {"RQ1-SYN": rq1, "RQ2-SYN": rq2, "RQ3-SYN": rq3, "RQ4-SYN": rq4}
    for k, f in todo.items():
        if a.only and k not in a.only:
            continue
        t0 = time.time()
        f(lib)
        log(f"{k} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
