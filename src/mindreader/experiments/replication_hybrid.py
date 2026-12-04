"""H6: confirmatory replication of the hybrid model on PokerStars $0.25/$0.50 (docs/PREREGISTRATION_HYBRID.md).

    python -m mindreader.datasets.phh_build --source handhq50      # build the replication stake first
    python -m mindreader.experiments.replication_hybrid

Primary test fixed in advance: hybrid (static kappa 8 tilted by a K=6, sticky-50 contextual HMM refitted on this stake,
rho = 0.5) against the static model on warm-cohort test decisions; supported if the 95% cluster-bootstrap interval of the
difference lies below zero and the mean is at most -0.002 nats per decision.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..bayes.hierarchical import smooth_tree
from ..datasets.handhq import DAY, PERIODS, HandHQ
from ..hmm.contextual import ContextualHMM
from ..models.dataset import group_of
from ..models.evaluation import cluster_bootstrap_diff, cluster_robustness, decision_logloss
from ..models.predictive import StaticModel, renormalise
from .exploratory_real import decompose_hybrid, hybrid_filter
from .registry import RESULTS, write_result

SEED = 20261204
T_END = 6 * DAY
RHO = 0.5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cohorts(hq: HandHQ, rng):
    tr, va, te = PERIODS["train"], PERIODS["validation"], PERIODS["test"]
    hp = hq.con.execute(f"""WITH hh AS (SELECT DISTINCT player, hand_key, t FROM d WHERE t < {T_END})
        SELECT player, SUM(CASE WHEN t < {tr[1]} THEN 1 ELSE 0 END) AS train,
               SUM(CASE WHEN t >= {va[0]} AND t < {va[1]} THEN 1 ELSE 0 END) AS validation,
               SUM(CASE WHEN t >= {te[0]} AND t < {T_END} THEN 1 ELSE 0 END) AS test
        FROM hh GROUP BY player ORDER BY player""").df()
    warm_pool = np.sort(hp[(hp.train >= 300) & (hp.test >= 300)].player.to_numpy())
    warm = rng.choice(warm_pool, size=min(300, len(warm_pool)), replace=False)
    other = np.sort(hp[(hp.train >= 200) & ~hp.player.isin(warm)].player.to_numpy())
    extra = rng.choice(other, size=max(0, min(len(other), 600 - len(warm))), replace=False)
    return warm, warm_pool, extra, hp


def _transfer_tables(tree, path: str):
    """Map the original stake's HMM (cells keyed by situation path) onto this stake's context tree: each cell takes the
    table of the same path, else of its deepest ancestor that exists in the original tree."""
    m = json.loads((RESULTS / "RQ2-REAL" / "hmm_model.json").read_text(encoding="utf-8"))
    idx = {k: i for i, k in enumerate(m["cells"])}
    theta, pop = np.asarray(m["theta"]), np.asarray(m["theta_pop"])
    rows = []
    for key in tree.keys:
        k = key
        while k not in idx and "|" in k:
            k = k.rsplit("|", 1)[0]
        rows.append(idx[k])
    rows = np.asarray(rows)
    return {"pi": np.asarray(m["pi"]), "A": np.asarray(m["A"]), "theta": theta[:, rows, :], "theta_pop": pop[rows],
            "mapped_exact": float(np.mean([k in idx for k in tree.keys]))}


def run(processed: str = "data/processed", source: str = "handhq50") -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    hq = HandHQ(processed, source)
    tree, index = hq.tree()
    warm, warm_pool, extra, hp = _cohorts(hq, rng)
    log(f"warm cohort {len(warm)} of {len(warm_pool)} eligible; HMM training players {len(warm) + len(extra)}")
    counts = hq.population_counts(tree, index, *PERIODS["train"])
    theta_pop = smooth_tree(counts, tree, kappa=8.0, root_kappa=1.0)
    rows = hq.con.execute(f"""SELECT family, action, bucket, COUNT(*) FROM d WHERE bucket >= 0 AND t < {PERIODS['train'][1]}
                              GROUP BY family, action, bucket""").fetchall()
    phi_c = np.ones((5, 3))
    for fam, act, b, n in rows:
        g = int(group_of(np.array([fam]), np.array([act]))[0])
        if g >= 0:
            phi_c[g, int(b)] += n
    phi_pop = phi_c / phi_c.sum(axis=1, keepdims=True)
    ds, _ = hq.decisions(warm, 0, T_END, tree=tree, index=index)
    hmm_ds, _ = hq.decisions(np.concatenate([warm, extra]), 0, PERIODS["train"][1], tree=tree, index=index)
    val = (ds.t >= PERIODS["validation"][0]) & (ds.t < PERIODS["validation"][1])
    test = (ds.t >= PERIODS["test"][0]) & (ds.t < T_END)
    log(f"decisions: warm {len(ds):,} (test {int(test.sum()):,}), HMM training {len(hmm_ds):,}")

    st = StaticModel(kappa=8.0)
    st.theta_pop = theta_pop
    p_static = st.predict_all(ds)
    ll_static = decision_logloss(p_static, ds.action)
    p_pop = renormalise(theta_pop[ds.leaf], ds.legal_matrix())
    log(f"static: val {ll_static[val].mean():.5f} test {ll_static[test].mean():.5f}")

    h = ContextualHMM(6, tree, switching=True, sticky=50.0, seed=SEED)
    h.theta_pop, h.phi_pop = theta_pop, phi_pop
    h.fit(hmm_ds, n_iter=40, restarts=2, tol=2e-6)
    hmm = {"pi": h.pi, "A": h.A, "theta": h.theta, "theta_pop": h.theta_pop}
    ll_hmm = decision_logloss(h.filter(ds)["pred"], ds.action)
    log(f"HMM alone: val {ll_hmm[val].mean():.5f} test {ll_hmm[test].mean():.5f} (fit {h.fit_info['iterations']} iterations)")

    grid, lls = [], {}
    for rho in (0.0, 0.25, 0.5, 1.0):
        ll = decision_logloss(hybrid_filter(ds, p_static, p_pop, hmm, rho), ds.action)
        lls[rho] = ll
        grid.append({"rho": rho, "val_log_loss": float(ll[val].mean()), "test_log_loss": float(ll[test].mean())})
        log(f"hybrid rho={rho}: val {grid[-1]['val_log_loss']:.5f} test {grid[-1]['test_log_loss']:.5f}")
    tr_tab = _transfer_tables(tree, "")
    p_pop25 = renormalise(tr_tab["theta_pop"][ds.leaf], ds.legal_matrix())
    ll_transfer = decision_logloss(hybrid_filter(ds, p_static, p_pop25, tr_tab, RHO), ds.action)
    log(f"transfer (original-stake HMM, rho 0.5): test {ll_transfer[test].mean():.5f}; cells mapped exactly {tr_tab['mapped_exact']:.1%}")

    cl = ds.player[test]
    primary = cluster_bootstrap_diff(lls[RHO][test], ll_static[test], cl, n_boot=2000, seed=SEED)
    supported = primary["ci95"][1] < 0 and primary["mean_diff"] <= -0.002
    opposite = primary["ci95"][0] > 0
    verdict = "supported" if supported else ("opposite direction" if opposite else "not supported")
    best_rho = min(grid, key=lambda r: r["val_log_loss"])["rho"]
    secondary = {
        "hmm_alone_vs_static": cluster_bootstrap_diff(ll_hmm[test], ll_static[test], cl, n_boot=2000, seed=SEED),
        "transfer_vs_static": cluster_bootstrap_diff(ll_transfer[test], ll_static[test], cl, n_boot=2000, seed=SEED),
        f"validation_selected_rho_{best_rho:g}_vs_static": cluster_bootstrap_diff(lls[best_rho][test], ll_static[test], cl,
                                                                                  n_boot=2000, seed=SEED),
    }
    # overlap with the original stake (descriptive)
    hq25 = HandHQ(processed, "handhq")
    hq25.con.execute("CREATE OR REPLACE TEMP TABLE w(player VARCHAR)")
    hq25.con.executemany("INSERT INTO w VALUES (?)", [(p,) for p in warm])
    overlap = hq25.con.execute("SELECT COUNT(DISTINCT player) FROM d WHERE player IN (SELECT player FROM w)").fetchone()[0]
    log(f"H6: hybrid - static = {primary['mean_diff']:+.5f} [{primary['ci95'][0]:+.5f}, {primary['ci95'][1]:+.5f}] -> {verdict}")

    # ---- post-hoc checks, added after the H6 result was known (151a1c1 is the script as first run); they do not
    # ---- enter the pre-registered decision above
    robust = cluster_robustness(lls[RHO][test], ll_static[test], cl)
    log(f"post-hoc: {robust['players_a_better']} of {robust['players']} players better with the hybrid (sign test p "
        f"{robust['sign_test_p']:.2g}); leaving one player out: {robust['leave_one_out_min']:+.5f} to "
        f"{robust['leave_one_out_max']:+.5f}")
    log("post-hoc decomposition:")
    decomp = decompose_hybrid(ds, test, p_static, p_pop, hmm, RHO, ll_static, SEED)
    dv = {r["variant"]: r for r in decomp}

    rec = write_result(
        "REP-HYBRID-50NL", "Confirmatory replication of the hybrid model on an untouched stake ($0.25/$0.50)", "RQ2",
        "historical-oos",
        {"hybrid_minus_static": primary["mean_diff"], "ci_lo": primary["ci95"][0], "ci_hi": primary["ci95"][1],
         "p_value": primary["p_value"], "test_log_loss_static": float(ll_static[test].mean()),
         "test_log_loss_hybrid": float(lls[RHO][test].mean()), "test_log_loss_hmm": float(ll_hmm[test].mean()),
         "test_log_loss_transfer": float(ll_transfer[test].mean()), "validation_selected_rho": best_rho,
         "warm_players": int(len(warm)), "eligible_players": int(len(warm_pool)), "test_decisions": int(test.sum()),
         "warm_players_also_at_25nl": int(overlap), "H6_supported": supported,
         "posthoc_players_better": robust["players_a_better"], "posthoc_sign_test_p": robust["sign_test_p"],
         "posthoc_leave_one_out_min": robust["leave_one_out_min"], "posthoc_leave_one_out_max": robust["leave_one_out_max"],
         **{f"posthoc_{k}_minus_static": v["mean_diff"] for k, v in dv.items()}},
        tables={"rho_grid": grid, "comparisons": [{"comparison": "H6_hybrid_rho0.5_vs_static", **primary, "verdict": verdict},
                                                  *[{"comparison": k, **v} for k, v in secondary.items()]],
                "hmm_states": h.state_profiles(),
                "posthoc_per_player": sorted(robust["per_player"], key=lambda r: r["mean_diff"]),
                "posthoc_decomposition": decomp},
        config={"pre_registration": "docs/PREREGISTRATION_HYBRID.md", "stake": "PokerStars $0.25/$0.50 6-max, 1-6 July 2009",
                "static": "kappa 8", "hmm": "K=6, sticky 50, 40 iterations, 2 restarts, tol 2e-6, refitted on this stake",
                "rho": RHO, "transfer_cells_mapped_exactly": tr_tab["mapped_exact"]},
        notes=("posthoc_* metrics and tables were added after the H6 result was known and are not part of the "
               "pre-registered decision; the script as first run is commit 151a1c1."),
        seeds=[SEED], data_provenance=hq.provenance(), oos=True,
        headline=(f"Replication on an untouched stake: the hybrid (rho 0.5, fixed in advance) vs the static model, "
                  f"{primary['mean_diff']:+.4f} nats per decision on {int(test.sum()):,} test decisions (95% CI "
                  f"{primary['ci95'][0]:+.4f} to {primary['ci95'][1]:+.4f}); pre-registered bar: CI below zero and at most "
                  f"-0.002."),
        verdict=verdict)
    log(f"done in {time.time() - t0:.0f}s")
    return rec


if __name__ == "__main__":
    run()
