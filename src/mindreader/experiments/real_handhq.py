"""Real-data study on HandHQ PokerStars 25NL 6-max (pre-registered H1-H4; see docs/PREREGISTRATION.md).

    python -m mindreader.experiments.real_handhq            # full run (~45-60 min on a laptop)
    python -m mindreader.experiments.real_handhq --quick    # pipeline smoke test with small cohorts

Writes results/RQ1-REAL, results/RQ2-REAL (H2-H4 + selection tables + HMM states + timelines), results/RQ3-REAL
and results/RQ4-REAL.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..bayes.beta_binomial import Beta
from ..bayes.hierarchical import EmpiricalBayesBeta, smooth_tree
from ..datasets.handhq import DAY, PERIODS, HandHQ
from ..hmm.contextual import ContextualHMM
from ..models.evaluation import calibration_table, cluster_bootstrap_diff, decision_logloss, holm, summarise
from ..models.predictive import FrequencyModel, LogisticModel, StaticModel, renormalise
from .registry import RESULTS, write_result

SEED = 20261129
T_TRAIN, T_VAL, T_TEST = PERIODS["train"], PERIODS["validation"], PERIODS["test"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------- H1
STATS = {
    "vpip": ("hand", "TRUE", "action IN (2, 5)"),     # per hand with a preflop decision: any call or raise
    "pfr": ("hand", "TRUE", "action = 5"),            # per hand with a preflop decision: any raise
    "three_bet": ("decision", "family = 2 AND path LIKE '%|vs_open|%'", "action = 5"),
    "fold_to_three_bet": ("decision", "family = 2 AND path LIKE '%|vs_3bet|%'", "action = 0"),
    "flop_cbet": ("decision", "family = 3 AND street = 1 AND path LIKE '%|initiative|%'", "action IN (3, 4)"),
    "fold_to_flop_bet": ("decision", "family = 4 AND street = 1 AND path LIKE '%|bet\\_%' ESCAPE '\\'", "action = 0"),
    "raise_flop_bet": ("decision", "family = 4 AND street = 1 AND path LIKE '%|bet\\_%' ESCAPE '\\'", "action = 5"),
    "river_bet_checked_to": ("decision", "family = 3 AND street = 3", "action IN (3, 4)"),
}


def stat_rows(hq: HandHQ, name: str, t0: int, t1: int):
    unit, opp, succ = STATS[name]
    # ORDER BY matters: the split-half draw below is seeded, so its input order must be deterministic (DuckDB's
    # parallel scan returns rows in varying order; a first run without it gave slightly different reliabilities)
    if unit == "hand":
        q = f"""SELECT player, hand_key, MAX(CASE WHEN {succ} THEN 1 ELSE 0 END) AS y FROM d
                WHERE street = 0 AND {opp} AND t >= {t0} AND t < {t1} GROUP BY player, hand_key ORDER BY player, hand_key"""
    else:
        q = f"""SELECT player, hand_key, CASE WHEN {succ} THEN 1 ELSE 0 END AS y FROM d
                WHERE {opp} AND t >= {t0} AND t < {t1} ORDER BY player, hand_key, "order\""""
    return hq.con.execute(q).df()


def run_h1(hq: HandHQ, quick: bool = False) -> dict:
    rng = np.random.default_rng(SEED)
    rows, curves, cells = [], [], []
    for name in STATS:
        tr = stat_rows(hq, name, *T_TRAIN)
        agg = tr.groupby("player")["y"].agg(["sum", "count"])
        eb = EmpiricalBayesBeta("ml").fit(agg["sum"].to_numpy(), agg["count"].to_numpy())
        n_star = eb.prior.a + eb.prior.b
        te = stat_rows(hq, name, *T_TEST)
        by_player = {p: g["y"].to_numpy() for p, g in te.groupby("player")}
        res = {"statistic": name, "prior_mean": eb.prior.mean, "n_star": n_star, "train_players": len(agg),
               "train_opportunities": int(agg["count"].sum())}
        grid = sorted(set([max(5, int(round(n_star / 2))), max(5, int(round(n_star))), max(5, int(round(2 * n_star)))]))
        for n in sorted(set(grid + [5, 10, 20, 40, 80, 160, 320])):
            pairs = []
            for p, y in by_player.items():
                if len(y) >= 2 * n:
                    pick = rng.permutation(len(y))[: 2 * n]
                    pairs.append((y[pick[:n]].mean(), y[pick[n:]].mean()))
            if len(pairs) < 30:
                continue
            a = np.array(pairs)
            if a[:, 0].std() == 0 or a[:, 1].std() == 0:
                continue
            r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
            pred = n / (n + n_star)
            curves.append({"statistic": name, "n": n, "players": len(a), "observed": r, "predicted": pred})
            if n in grid:
                cells.append({"statistic": name, "n": n, "players": len(a), "observed": r, "predicted": pred,
                              "abs_error": abs(r - pred), "within_0_10": abs(r - pred) <= 0.10})
        rows.append(res)
        log(f"H1 {name}: n* = {n_star:.1f}, prior mean {eb.prior.mean:.3f}")
    share = float(np.mean([c["within_0_10"] for c in cells])) if cells else float("nan")
    supported = bool(share >= 0.8)
    rec = write_result(
        "RQ1-REAL", "How many hands until a player's statistics are reliable? (HandHQ 25NL)", "RQ1", "historical-oos",
        {"cells": len(cells), "share_within_0_10": share, "H1_supported": supported,
         **{f"n_star_{r['statistic']}": r["n_star"] for r in rows}},
        tables={"stabilisation": rows, "cells": cells, "reliability_curves": curves},
        config={"prior_fit": "type-II ML (Minka) on training players", "measured_on": "test-period players, split-half",
                "statistics": {k: v[1] + " -> " + v[2] for k, v in STATS.items()}},
        seeds=[SEED], data_provenance=hq.provenance(), oos=True,
        headline=(f"The empirical-Bayes stabilisation point n* = a + b predicted split-half reliability within 0.10 in "
                  f"{share:.0%} of {len(cells)} (statistic, n) cells (pre-registered bar: 80%)."),
        verdict="supported" if supported else "not supported")
    return rec


# ----------------------------------------------------------------------------------------------------- H2-H4
def run_models(hq: HandHQ, quick: bool = False) -> dict:
    rng = np.random.default_rng(SEED)
    tree, index = hq.tree()
    hp = hq.hands_per_period()
    warm_pool = np.sort(hp[(hp.train >= 300) & (hp.test >= 300)].player.to_numpy())
    cold_pool = np.sort(hp[(hp.train == 0) & (hp.test >= 200)].player.to_numpy())
    n_warm, n_cold, n_hmm = (40, 40, 120) if quick else (300, 300, 600)
    warm = rng.choice(warm_pool, size=min(n_warm, len(warm_pool)), replace=False)
    cold = rng.choice(cold_pool, size=min(n_cold, len(cold_pool)), replace=False)
    other = np.sort(hp[(hp.train >= 200) & ~hp.player.isin(warm)].player.to_numpy())
    extra = rng.choice(other, size=max(0, n_hmm - len(warm)), replace=False)
    log(f"cohorts: warm {len(warm)} of {len(warm_pool)}, cold {len(cold)} of {len(cold_pool)}, hmm-train {len(warm) + len(extra)}")

    counts = hq.population_counts(tree, index, *T_TRAIN)
    theta_pop = smooth_tree(counts, tree, kappa=8.0, root_kappa=1.0)
    rows = hq.con.execute(f"""SELECT family, action, bucket, COUNT(*) FROM d WHERE bucket >= 0 AND t < {T_TRAIN[1]}
                              GROUP BY family, action, bucket""").fetchall()
    from ..models.dataset import group_of
    phi_c = np.ones((5, 3))
    for fam, act, b, n in rows:
        g = int(group_of(np.array([fam]), np.array([act]))[0])
        if g >= 0:
            phi_c[g, int(b)] += n
    phi_pop = phi_c / phi_c.sum(axis=1, keepdims=True)

    warm_ds, warm_df = hq.decisions(warm, tree=tree, index=index)
    cold_ds, cold_df = hq.decisions(cold, tree=tree, index=index)
    hmm_ds, _ = hq.decisions(np.concatenate([warm, extra]), 0, T_TRAIN[1], tree=tree, index=index)
    log(f"decisions: warm {len(warm_ds):,}, cold {len(cold_ds):,}, hmm-train {len(hmm_ds):,}")
    wv = (warm_ds.t >= T_VAL[0]) & (warm_ds.t < T_VAL[1])
    wt = warm_ds.t >= T_TEST[0]
    ct = cold_ds.t >= T_TEST[0]

    preds, scores = {}, []

    def score(name, family, cfg, pw, pc=None):
        lw = decision_logloss(pw, warm_ds.action)
        row = {"model": name, "family": family, **cfg, "val_log_loss": float(lw[wv].mean()),
               "test_log_loss": float(lw[wt].mean()), "test_brier": summarise(pw, warm_ds, wt)["brier"],
               "test_accuracy": summarise(pw, warm_ds, wt)["accuracy"]}
        if pc is not None:
            row["cold_test_log_loss"] = float(decision_logloss(pc, cold_ds.action)[ct].mean())
        scores.append(row)
        preds[name] = (pw, pc)
        log(f"  {name:28s} val {row['val_log_loss']:.5f} test {row['test_log_loss']:.5f}"
            + (f" cold {row['cold_test_log_loss']:.5f}" if pc is not None else ""))

    pop = lambda ds: renormalise(theta_pop[ds.leaf], ds.legal_matrix())
    score("population", "population", {}, pop(warm_ds), pop(cold_ds))
    for lev, nm in ((1, "frequency"), (4, "leaf_frequency")):
        m = FrequencyModel(level=lev)
        score(nm, nm, {"level": lev}, m.predict_all(warm_ds), m.predict_all(cold_ds))
    kappas = [8.0] if quick else [2.0, 4.0, 8.0, 16.0, 32.0]
    for k in kappas:
        m = StaticModel(kappa=k)
        m.theta_pop = theta_pop
        score(f"static_k{k:g}", "static", {"kappa": k}, m.predict_all(warm_ds), m.predict_all(cold_ds))
    best_static = min((r for r in scores if r["family"] == "static"), key=lambda r: r["val_log_loss"])
    kb = best_static["kappa"]
    lams = [0.95, 0.99] if quick else [0.9, 0.95, 0.98, 0.99, 0.995, 0.998]
    for lam in lams:
        m = StaticModel(kappa=kb, forgetting=lam)
        m.theta_pop = theta_pop
        score(f"forgetting_l{lam:g}", "forgetting", {"kappa": kb, "lambda": lam}, m.predict_all(warm_ds), m.predict_all(cold_ds))

    hmm_fits = {}
    Ks = [2, 3] if quick else [2, 3, 4, 6]
    stickies = [10.0, 50.0]
    for switching in (False, True):
        for K in Ks:
            for st in (stickies if switching else [50.0]):
                t0 = time.time()
                h = ContextualHMM(K, tree, switching=switching, sticky=st, seed=SEED)
                h.theta_pop, h.phi_pop = theta_pop, phi_pop
                h.fit(hmm_ds, n_iter=8 if quick else 40, restarts=1 if quick else 2, tol=2e-6)
                fam = "hmm" if switching else "mixture"
                name = f"{fam}_K{K}" + (f"_s{st:g}" if switching else "")
                hmm_fits[name] = h
                fw, fc = h.filter(warm_ds), h.filter(cold_ds)
                score(name, fam, {"K": K, "sticky": st if switching else None,
                                  "train_loglik_per_decision": h.fit_info["loglik_per_decision"],
                                  "iterations": h.fit_info["iterations"], "fit_seconds": round(time.time() - t0, 1)},
                      fw["pred"], fc["pred"])
                preds[name] = (fw["pred"], fc["pred"], fw)
    m = LogisticModel(seed=SEED).fit(hmm_ds)
    score("logistic", "logistic", {"C": 1.0}, m.predict_all(warm_ds), m.predict_all(cold_ds))

    sel = {}
    for fam in ("static", "forgetting", "mixture", "hmm"):
        sel[fam] = min((r for r in scores if r["family"] == fam), key=lambda r: r["val_log_loss"])["model"]
    log(f"selected on validation: {sel}")
    L = lambda name, cold=False: decision_logloss(preds[name][1] if cold else preds[name][0],
                                                  (cold_ds if cold else warm_ds).action)
    lw = {n: L(n)[wt] for n in preds}
    cl_w = warm_ds.player[wt]
    lc = {n: L(n, True)[ct] for n in preds if preds[n][1] is not None}
    cl_c = cold_ds.player[ct]
    comps = {
        "H2_hmm_vs_static": cluster_bootstrap_diff(lw[sel["hmm"]], lw[sel["static"]], cl_w, seed=SEED),
        "H3_forgetting_vs_static": cluster_bootstrap_diff(lw[sel["forgetting"]], lw[sel["static"]], cl_w, seed=SEED),
        "H4a_static_vs_frequency_cold": cluster_bootstrap_diff(lc[sel["static"]], lc["frequency"], cl_c, seed=SEED),
        "H4b_static_vs_leaf_frequency_cold": cluster_bootstrap_diff(lc[sel["static"]], lc["leaf_frequency"], cl_c, seed=SEED),
    }
    extra_comps = {
        "mixture_vs_static": cluster_bootstrap_diff(lw[sel["mixture"]], lw[sel["static"]], cl_w, seed=SEED),
        "hmm_vs_mixture": cluster_bootstrap_diff(lw[sel["hmm"]], lw[sel["mixture"]], cl_w, seed=SEED),
        "hmm_vs_forgetting": cluster_bootstrap_diff(lw[sel["hmm"]], lw[sel["forgetting"]], cl_w, seed=SEED),
        "static_vs_population": cluster_bootstrap_diff(lw[sel["static"]], lw["population"], cl_w, seed=SEED),
        "logistic_vs_static": cluster_bootstrap_diff(lw["logistic"], lw[sel["static"]], cl_w, seed=SEED),
        "hmm_vs_static_cold": cluster_bootstrap_diff(lc[sel["hmm"]], lc[sel["static"]], cl_c, seed=SEED),
    }
    adj = holm({k: v["p_value"] for k, v in comps.items()})
    verdicts = {}
    for k, v in comps.items():
        v["p_holm"] = adj[k]
        better = v["mean_diff"] < 0
        meaningful = abs(v["mean_diff"]) >= 0.002
        verdicts[k] = ("supported" if (better and v["p_holm"] < 0.05 and meaningful) else
                       ("opposite direction" if (not better and v["p_holm"] < 0.05 and meaningful) else "not supported"))
        v["verdict"] = verdicts[k]
    h4 = "supported" if verdicts["H4a_static_vs_frequency_cold"] == verdicts["H4b_static_vs_leaf_frequency_cold"] == "supported" \
        else "not supported"

    # interpretation of the selected HMM and calibration
    hsel = hmm_fits[sel["hmm"]]
    profiles = hsel.state_profiles()
    for i, p in enumerate(profiles):
        p["state"] = i
        p["expected_duration_hands"] = float(hsel.expected_duration()[i])
    calib = {n: calibration_table(preds[n][0][wt], warm_ds.action[wt]) for n in
             ("population", sel["static"], sel["hmm"])}
    # timelines of the hidden state for 12 warm players (state probability after each hand, test period)
    fw = preds[sel["hmm"]][2]
    step_of, step_player, step_hand, bounds = warm_ds.steps()
    step_t = np.zeros(len(step_player), dtype=np.int64)
    step_t[step_of] = warm_ds.t
    timelines = []
    for p in rng.choice(len(warm_ds.names), size=min(12, len(warm_ds.names)), replace=False):
        b0, b1 = bounds[p], bounds[p + 1]
        sel_steps = np.arange(b0, b1)
        sel_steps = sel_steps[step_t[sel_steps] >= T_TEST[0]][:600]
        timelines.append({"player": warm_ds.names[p], "hands": int(len(sel_steps)),
                          "t": step_t[sel_steps].tolist(), "post": np.round(fw["post"][sel_steps], 4).tolist()})
    tag = "-QUICK" if quick else ""
    out = RESULTS / f"RQ2-REAL{tag}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "timelines.json", "w", encoding="utf-8") as f:
        json.dump({"model": sel["hmm"], "profiles": profiles, "timelines": timelines}, f)
    hsel.save(out / "hmm_model.json")

    common = dict(seeds=[SEED], data_provenance=hq.provenance(),
                  config={"cohorts": {"warm": len(warm), "cold": len(cold), "hmm_train": len(warm) + len(extra)},
                          "periods": {"train": "2009-07-01..03", "validation": "2009-07-04", "test": "2009-07-05..06"},
                          "selected": sel, "quick": quick})
    h2 = comps["H2_hmm_vs_static"]
    rec2 = write_result(
        f"RQ2-REAL{tag}", "Does a hidden-state model predict real opponents better than static statistics?", "RQ2",
        "historical-oos",
        {"test_log_loss_population": next(r["test_log_loss"] for r in scores if r["model"] == "population"),
         "test_log_loss_static": best_static["test_log_loss"],
         "test_log_loss_hmm": next(r["test_log_loss"] for r in scores if r["model"] == sel["hmm"]),
         "test_log_loss_mixture": next(r["test_log_loss"] for r in scores if r["model"] == sel["mixture"]),
         "test_log_loss_forgetting": next(r["test_log_loss"] for r in scores if r["model"] == sel["forgetting"]),
         "test_log_loss_logistic": next(r["test_log_loss"] for r in scores if r["model"] == "logistic"),
         "H2_mean_diff": h2["mean_diff"], "H2_p_holm": h2["p_holm"],
         "test_decisions_warm": int(wt.sum()), "test_decisions_cold": int(ct.sum())},
        tables={"model_scores": scores, "comparisons": [{"comparison": k, **v} for k, v in {**comps, **extra_comps}.items()],
                "hmm_states": profiles,
                "calibration": [{"model": n, **row} for n, rows in calib.items() for row in rows]},
        headline=(f"Selected HMM ({sel['hmm']}) vs static ({sel['static']}): {h2['mean_diff']:+.4f} nats per decision "
                  f"on the test period (95% CI {h2['ci95'][0]:+.4f} to {h2['ci95'][1]:+.4f}, Holm p = {h2['p_holm']:.3g})."),
        verdict=verdicts["H2_hmm_vs_static"], oos=True, **common)
    h3 = comps["H3_forgetting_vs_static"]
    lam_rows = [r for r in scores if r["family"] in ("static", "forgetting")]
    write_result(
        f"RQ3-REAL{tag}", "How fast should an opponent model adapt? (forgetting factor on real data)", "RQ3",
        "historical-oos", {"best_lambda": next(r.get("lambda") for r in scores if r["model"] == sel["forgetting"]),
                           "H3_mean_diff": h3["mean_diff"], "H3_p_holm": h3["p_holm"],
                           "hmm_expected_durations": float(np.mean(hsel.expected_duration()))},
        tables={"lambda_curve": lam_rows},
        headline=(f"Best forgetting on validation ({sel['forgetting']}) vs no forgetting: {h3['mean_diff']:+.4f} nats per "
                  f"decision on test (Holm p = {h3['p_holm']:.3g})."), verdict=verdicts["H3_forgetting_vs_static"],
        oos=True, **common)
    write_result(
        f"RQ4-REAL{tag}", "Avoiding over-fitting on small samples: new players and model size", "RQ4", "historical-oos",
        {"cold_static": next(r["cold_test_log_loss"] for r in scores if r["model"] == sel["static"]),
         "cold_frequency": next(r["cold_test_log_loss"] for r in scores if r["model"] == "frequency"),
         "cold_leaf_frequency": next(r["cold_test_log_loss"] for r in scores if r["model"] == "leaf_frequency"),
         "cold_population": next(r["cold_test_log_loss"] for r in scores if r["model"] == "population"),
         "H4a_p_holm": comps["H4a_static_vs_frequency_cold"]["p_holm"],
         "H4b_p_holm": comps["H4b_static_vs_leaf_frequency_cold"]["p_holm"]},
        tables={"cold_scores": [{k: r[k] for k in ("model", "family", "cold_test_log_loss") if k in r} for r in scores],
                "hmm_size": [r for r in scores if r["family"] in ("hmm", "mixture")]},
        headline=(f"New players (no history): static hierarchical vs raw HUD frequencies "
                  f"{comps['H4a_static_vs_frequency_cold']['mean_diff']:+.4f} and vs finest-situation frequencies "
                  f"{comps['H4b_static_vs_leaf_frequency_cold']['mean_diff']:+.4f} nats per decision."),
        verdict=h4, oos=True, **common)
    return rec2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-h1", action="store_true")
    ap.add_argument("--only-h1", action="store_true")
    a = ap.parse_args(argv)
    hq = HandHQ(a.processed)
    t0 = time.time()
    if not a.skip_h1 and not a.quick:
        run_h1(hq)
    if not a.only_h1:
        run_models(hq, quick=a.quick)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
