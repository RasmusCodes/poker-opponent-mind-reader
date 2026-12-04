"""H7-H9: where does the hybrid's gain come from? Confirmatory test on PokerStars $0.25/$0.50 hands from 7-18 July 2009
(docs/PREREGISTRATION_DECOMPOSITION.md).

    python -m mindreader.experiments.replication_decomposition            # the pre-registered test (about 20 minutes)
    python -m mindreader.experiments.replication_decomposition --check    # 1-6 July again: must reproduce H6 exactly

After the H6 result was known, a decomposition of the hybrid suggested that nearly all of its gain survives when only a
player's earlier hands inform the hidden state, and that one fixed state per player keeps much less of it. This module
re-tests both on hands no analysis had used: two consecutive 6-day windows (7-12 and 13-18 July), each with exactly the
H6 rules (train 3 days, validation 1, test 2; warm cohort >= 300 hands in train and in test; static kappa 8; HMM K = 6,
sticky 50, refitted per window; rho = 0.5). Test decisions of both windows are pooled and every interval resamples
players, so a player who qualifies in both windows is one cluster. Secondary: one long window, 7-20 July (7/1/6 days).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..bayes.hierarchical import smooth_tree
from ..datasets.handhq import DAY, HandHQ
from ..hmm.contextual import ContextualHMM
from ..models.dataset import group_of
from ..models.evaluation import cluster_bootstrap_diff, cluster_bootstrap_ratio, cluster_robustness, decision_logloss
from ..models.predictive import StaticModel, renormalise
from .exploratory_real import hybrid_filter, hybrid_variants
from .registry import RESULTS, write_result

SEED = 20090718
RHO = 0.5
N_BOOT = 2000
SHORT = (3, 1, 2)                                       # train, validation and test days: the H6 rules
WINDOWS = {"W2": (6 * DAY, SHORT), "W3": (12 * DAY, SHORT)}   # 7-12 and 13-18 July (t: seconds since 1 July 00:00 ET)
LONG = (6 * DAY, (7, 1, 6))                             # secondary: 7-20 July, 7 train, 1 validation and 6 test days
VARIANTS = ("switching", "across_hands_only", "within_hand_only", "fixed_type")
H6_SEED, H6_WINDOW = 20261204, (0, SHORT)               # the H6 replication: 1-6 July, its seed
MIN_GAIN = 0.002            # H7: the hybrid's gain over static, nats per decision (as H6)
MIN_SHARE_LO = 0.75         # H8: lower 95% bound of the share of the gain kept by earlier hands alone
OPPOSITE_SHARE_HI = 0.5     # H8 opposite: upper bound below one half
MIN_SWITCH_SHARE = 0.5      # H9: share of the gain lost without switching (point estimate)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eligible(hq: HandHQ, t0: int, days=SHORT) -> tuple[np.ndarray, "object"]:
    """Hands per player in the window's training and test days; warm = >= 300 in both (sorted names)."""
    tr1, va1 = t0 + days[0] * DAY, t0 + (days[0] + days[1]) * DAY
    t_end = va1 + days[2] * DAY
    hp = hq.con.execute(f"""WITH hh AS (SELECT DISTINCT player, hand_key, t FROM d WHERE t >= {t0} AND t < {t_end})
        SELECT player, SUM(CASE WHEN t < {tr1} THEN 1 ELSE 0 END) AS train,
               SUM(CASE WHEN t >= {va1} THEN 1 ELSE 0 END) AS test
        FROM hh GROUP BY player ORDER BY player""").df()
    return np.sort(hp[(hp.train >= 300) & (hp.test >= 300)].player.to_numpy()), hp


def run_window(hq: HandHQ, tree, index, t0: int, days=SHORT, seed: int = SEED, extras: bool = True) -> dict:
    """One window with the H6 rules, starting at t0 (seconds since 1 July 00:00 ET).

    Returns the per-decision log-loss of the static model and of every hybrid variant (rho 0.5) on all of the warm
    cohort's decisions in the window, with validation and test masks and the cohort counts. extras adds the HMM alone
    and the rho grid {0, 0.25, 0.5, 1}. With t0 = 0 and the H6 seed this is exactly the H6 replication's computation.
    """
    tr1, va1 = t0 + days[0] * DAY, t0 + (days[0] + days[1]) * DAY
    t_end = va1 + days[2] * DAY
    rng = np.random.default_rng(seed)
    warm_pool, hp = eligible(hq, t0, days)
    warm = rng.choice(warm_pool, size=min(300, len(warm_pool)), replace=False)
    other = np.sort(hp[(hp.train >= 200) & ~hp.player.isin(warm)].player.to_numpy())
    extra = rng.choice(other, size=max(0, min(len(other), 600 - len(warm))), replace=False)
    log(f"window {t0 // DAY + 1}-{t_end // DAY} July: warm cohort {len(warm)} of {len(warm_pool)} eligible; "
        f"HMM training players {len(warm) + len(extra)}")
    theta_pop = smooth_tree(hq.population_counts(tree, index, t0, tr1), tree, kappa=8.0, root_kappa=1.0)
    rows = hq.con.execute(f"""SELECT family, action, bucket, COUNT(*) FROM d WHERE bucket >= 0 AND t >= {t0} AND t < {tr1}
                              GROUP BY family, action, bucket""").fetchall()
    phi_c = np.ones((5, 3))
    for fam, act, b, n in rows:
        g = int(group_of(np.array([fam]), np.array([act]))[0])
        if g >= 0:
            phi_c[g, int(b)] += n
    phi_pop = phi_c / phi_c.sum(axis=1, keepdims=True)
    ds, _ = hq.decisions(warm, t0, t_end, tree=tree, index=index)
    hmm_ds, _ = hq.decisions(np.concatenate([warm, extra]), t0, tr1, tree=tree, index=index)
    val = (ds.t >= tr1) & (ds.t < va1)
    test = (ds.t >= va1) & (ds.t < t_end)
    log(f"decisions: warm {len(ds):,} (test {int(test.sum()):,}), HMM training {len(hmm_ds):,}")

    st = StaticModel(kappa=8.0)
    st.theta_pop = theta_pop
    p_static = st.predict_all(ds)
    p_pop = renormalise(theta_pop[ds.leaf], ds.legal_matrix())
    h = ContextualHMM(6, tree, switching=True, sticky=50.0, seed=seed)
    h.theta_pop, h.phi_pop = theta_pop, phi_pop
    h.fit(hmm_ds, n_iter=40, restarts=2, tol=2e-6)
    hmm = {"pi": h.pi, "A": h.A, "theta": h.theta, "theta_pop": h.theta_pop}
    ll = {"static": decision_logloss(p_static, ds.action)}
    for name, (hv, within) in hybrid_variants(hmm).items():
        ll[name] = decision_logloss(hybrid_filter(ds, p_static, p_pop, hv, RHO, within_hand=within), ds.action)
        log(f"  {name}: test {ll[name][test].mean():.5f} (static {ll['static'][test].mean():.5f})")
    grid = []
    if extras:
        ll["hmm"] = decision_logloss(h.filter(ds)["pred"], ds.action)
        for rho in (0.0, 0.25, 0.5, 1.0):
            lr = ll["switching"] if rho == RHO else decision_logloss(hybrid_filter(ds, p_static, p_pop, hmm, rho),
                                                                     ds.action)
            grid.append({"rho": rho, "val_log_loss": float(lr[val].mean()), "test_log_loss": float(lr[test].mean())})
    return {"first_day": t0 // DAY + 1, "last_day": t_end // DAY, "days": list(days), "warm": int(len(warm)),
            "eligible": int(len(warm_pool)), "hmm_players": int(len(warm) + len(extra)), "decisions": int(len(ds)),
            "test_decisions": int(test.sum()), "hmm_decisions": int(len(hmm_ds)),
            "player": np.asarray(ds.names)[ds.player], "val": val, "test": test, "ll": ll, "grid": grid,
            "hmm_states": h.state_profiles(), "fit_iterations": h.fit_info["iterations"],
            "warm_players": sorted(str(p) for p in warm)}


def summarise(wins: list[dict], seed: int = SEED) -> dict:
    """Pooled test-decision statistics over windows; clusters are players (by name, across windows)."""
    cl = np.concatenate([w["player"][w["test"]] for w in wins])
    L = {k: np.concatenate([w["ll"][k][w["test"]] for w in wins]) for k in ("static", *VARIANTS)}
    gain = {k: L["static"] - L[k] for k in VARIANTS}
    return {
        "test_log_loss": {k: float(v.mean()) for k, v in L.items()},
        "minus_static": {k: cluster_bootstrap_diff(L[k], L["static"], cl, N_BOOT, seed) for k in VARIANTS},
        "share_of_gain": {k: cluster_bootstrap_ratio(gain[k], gain["switching"], cl, N_BOOT, seed) for k in VARIANTS[1:]},
        "switching_minus_fixed": cluster_bootstrap_diff(L["switching"], L["fixed_type"], cl, N_BOOT, seed),
        "switching_minus_across": cluster_bootstrap_diff(L["switching"], L["across_hands_only"], cl, N_BOOT, seed),
        "robustness": cluster_robustness(L["switching"], L["static"], cl),
        "players": int(len(np.unique(cl))), "test_decisions": int(len(cl)),
    }


def verdicts(s: dict) -> dict:
    """The pre-registered decision rules (docs/PREREGISTRATION_DECOMPOSITION.md)."""
    h7 = s["minus_static"]["switching"]
    gain_significant = h7["ci95"][1] < 0
    if gain_significant and h7["mean_diff"] <= -MIN_GAIN:
        v7 = "supported"
    elif h7["ci95"][0] > 0:
        v7 = "opposite direction"
    else:
        v7 = "not supported"
    sh = s["share_of_gain"]["across_hands_only"]
    if not gain_significant:
        v8 = "not evaluable"
    elif sh["ci95"][0] >= MIN_SHARE_LO:
        v8 = "supported"
    elif sh["ci95"][1] < OPPOSITE_SHARE_HI:
        v8 = "opposite direction"
    else:
        v8 = "not supported"
    fx = s["switching_minus_fixed"]
    needs_switching = 1.0 - s["share_of_gain"]["fixed_type"]["ratio"]
    if not gain_significant:
        v9 = "not evaluable"
    elif fx["ci95"][1] < 0 and needs_switching >= MIN_SWITCH_SHARE:
        v9 = "supported"
    elif fx["ci95"][0] > 0:
        v9 = "opposite direction"
    else:
        v9 = "not supported"
    return {"H7": v7, "H8": v8, "H9": v9, "share_needing_switching": needs_switching}


def _fmt(c: dict) -> str:
    return f"{c['mean_diff']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]"


def _print_summary(name: str, s: dict, v: dict) -> None:
    log(f"{name}: {s['players']} players, {s['test_decisions']:,} test decisions")
    for k in VARIANTS:
        log(f"  {k:18s} minus static {_fmt(s['minus_static'][k])}")
    for k, r in s["share_of_gain"].items():
        log(f"  share of the gain kept by {k}: {r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
    log(f"  switching minus fixed type {_fmt(s['switching_minus_fixed'])}; switching minus across-hands-only "
        f"{_fmt(s['switching_minus_across'])}")
    log(f"  H7 {v['H7']} | H8 {v['H8']} | H9 {v['H9']} (share needing switching {v['share_needing_switching']:.3f})")


def _variant_rows(s: dict, label: str) -> list[dict]:
    rows = []
    for k in VARIANTS:
        c = s["minus_static"][k]
        r = s["share_of_gain"].get(k)
        rows.append({"window": label, "variant": k, "test_log_loss": s["test_log_loss"][k], "mean_diff": c["mean_diff"],
                     "ci95": c["ci95"], "p_value": c["p_value"], "share_of_gain": r["ratio"] if r else 1.0,
                     "share_ci95": r["ci95"] if r else [1.0, 1.0], "players": c["players"], "decisions": c["decisions"]})
    return rows


def check(processed: str = "data/processed") -> dict:
    """Re-run 1-6 July with the H6 seed: every H6 number must come out identical. Also writes the H7-H9 statistics on
    those (already used) days, the reference values the pre-registration quotes."""
    hq = HandHQ(processed, "handhq50")
    tree, index = hq.tree()
    w = run_window(hq, tree, index, *H6_WINDOW, seed=H6_SEED)
    s = summarise([w], seed=H6_SEED)
    rec = json.loads((RESULTS / "REP-HYBRID-50NL" / "result.json").read_text(encoding="utf-8"))["metrics"]
    pairs = {"hybrid_minus_static": s["minus_static"]["switching"]["mean_diff"],
             "ci_lo": s["minus_static"]["switching"]["ci95"][0], "ci_hi": s["minus_static"]["switching"]["ci95"][1],
             "test_log_loss_static": s["test_log_loss"]["static"], "test_log_loss_hybrid": s["test_log_loss"]["switching"],
             "test_log_loss_hmm": float(w["ll"]["hmm"][w["test"]].mean()),
             **{f"posthoc_{k}_minus_static": s["minus_static"][k]["mean_diff"] for k in VARIANTS}}
    diffs = {k: abs(v - rec[k]) for k, v in pairs.items()}
    for k, d in diffs.items():
        log(f"  {k}: H6 record {rec[k]:+.10f}, re-run {pairs[k]:+.10f}, |diff| {d:.1e}")
    ok = max(diffs.values()) < 1e-12
    v = verdicts(s)
    _print_summary("1-6 July (already used; reference only)", s, v)
    out = {"what": "H7-H9 statistics on 1-6 July (the H6 window, already analysed), computed while writing "
                   "docs/PREREGISTRATION_DECOMPOSITION.md, before any model was fitted on 7-20 July",
           "reproduces_H6_exactly": ok, "max_abs_diff_vs_H6_record": max(diffs.values()),
           "players": s["players"], "test_decisions": s["test_decisions"],
           "variants": _variant_rows(s, "1-6 July"),
           "switching_minus_fixed": s["switching_minus_fixed"], "switching_minus_across": s["switching_minus_across"],
           "verdicts_if_these_were_the_test_data": v}
    path = RESULTS / "REP-DECOMP-50NL" / "reference_1-6_july.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    log(f"reproduces H6 exactly: {ok}; wrote {path}")
    if not ok:
        raise SystemExit("the window code does not reproduce the H6 replication")
    return out


def run(processed: str = "data/processed") -> dict:
    t0 = time.time()
    hq = HandHQ(processed, "handhq50")
    tree, index = hq.tree()
    wins = {name: run_window(hq, tree, index, start, days, seed=SEED) for name, (start, days) in WINDOWS.items()}
    s = summarise(list(wins.values()))
    v = verdicts(s)
    _print_summary("H7-H9, 7-12 and 13-18 July pooled", s, v)
    per = {name: summarise([w]) for name, w in wins.items()}
    for name, sw in per.items():
        _print_summary(f"secondary: {name} alone", sw, verdicts(sw))
    log("secondary: one long window, 7-20 July (7 train, 1 validation, 6 test days)")
    lw = run_window(hq, tree, index, *LONG, seed=SEED, extras=False)
    sl = summarise([lw])
    _print_summary("secondary: 7-20 July long window", sl, verdicts(sl))

    # secondary: the rho grid (pooled over both windows, decision-weighted) and the HMM alone
    grid = []
    for i, rho in enumerate((0.0, 0.25, 0.5, 1.0)):
        nv = sum(int(w["val"].sum()) for w in wins.values())
        nt = sum(int(w["test"].sum()) for w in wins.values())
        grid.append({"rho": rho,
                     "val_log_loss": sum(w["grid"][i]["val_log_loss"] * int(w["val"].sum()) for w in wins.values()) / nv,
                     "test_log_loss": sum(w["grid"][i]["test_log_loss"] * int(w["test"].sum()) for w in wins.values()) / nt})
    best_rho = min(grid, key=lambda r: r["val_log_loss"])["rho"]
    cl = np.concatenate([w["player"][w["test"]] for w in wins.values()])
    l_st = np.concatenate([w["ll"]["static"][w["test"]] for w in wins.values()])
    hmm_alone = cluster_bootstrap_diff(np.concatenate([w["ll"]["hmm"][w["test"]] for w in wins.values()]), l_st, cl,
                                       N_BOOT, SEED)
    # descriptive: who the players are
    h6_warm = set(eligible(hq, *H6_WINDOW)[0].tolist())
    warm_all = sorted(set(wins["W2"]["warm_players"]) | set(wins["W3"]["warm_players"]))
    hq25 = HandHQ(processed, "handhq")
    hq25.con.execute("CREATE OR REPLACE TEMP TABLE w(player VARCHAR)")
    hq25.con.executemany("INSERT INTO w VALUES (?)", [(p,) for p in warm_all])
    at25 = hq25.con.execute("SELECT COUNT(DISTINCT player) FROM d WHERE player IN (SELECT player FROM w)").fetchone()[0]
    both = len(set(wins["W2"]["warm_players"]) & set(wins["W3"]["warm_players"]))
    in_h6 = len(set(warm_all) & h6_warm)
    log(f"players: {len(warm_all)} distinct ({both} in both windows), {in_h6} also in the H6 cohort, {at25} also at "
        f"$0.10/$0.25; HMM alone minus static {_fmt(hmm_alone)}; validation-selected rho {best_rho:g}")

    sh, fx = s["share_of_gain"], s["switching_minus_fixed"]
    h7 = s["minus_static"]["switching"]
    comparisons = [
        {"comparison": "H7_hybrid_rho0.5_vs_static", **h7, "verdict": v["H7"]},
        {"comparison": "H8_share_of_gain_kept_by_earlier_hands_only", "mean_diff": sh["across_hands_only"]["ratio"],
         "ci95": sh["across_hands_only"]["ci95"], "p_value": None, "players": s["players"],
         "decisions": s["test_decisions"], "verdict": v["H8"]},
        {"comparison": "H9_switching_vs_fixed_type", **fx, "share_needing_switching": v["share_needing_switching"],
         "verdict": v["H9"]},
        {"comparison": "within_hand_increment_switching_vs_across_hands_only", **s["switching_minus_across"]},
        {"comparison": "hmm_alone_vs_static", **hmm_alone},
    ]
    windows = [{"window": name, "first_day": w["first_day"], "last_day": w["last_day"], "train_validation_test_days":
                w["days"], "warm_players": w["warm"], "eligible": w["eligible"], "hmm_players": w["hmm_players"],
                "hmm_decisions": w["hmm_decisions"], "test_decisions": w["test_decisions"],
                "hmm_fit_iterations": w["fit_iterations"]}
               for name, w in {**wins, "L": lw}.items()]
    verdict = f"H7 {v['H7']}; H8 {v['H8']}; H9 {v['H9']}"
    rec = write_result(
        "REP-DECOMP-50NL", "Confirmatory test of where the hybrid's gain comes from ($0.25/$0.50, 7-18 July)", "RQ2",
        "historical-oos",
        {"hybrid_minus_static": h7["mean_diff"], "ci_lo": h7["ci95"][0], "ci_hi": h7["ci95"][1],
         "p_value": h7["p_value"], "share_earlier_hands_only": sh["across_hands_only"]["ratio"],
         "share_ci_lo": sh["across_hands_only"]["ci95"][0], "share_ci_hi": sh["across_hands_only"]["ci95"][1],
         "share_within_hand_only": sh["within_hand_only"]["ratio"], "share_fixed_type": sh["fixed_type"]["ratio"],
         "share_needing_switching": v["share_needing_switching"], "switching_minus_fixed": fx["mean_diff"],
         "switching_minus_fixed_ci_lo": fx["ci95"][0], "switching_minus_fixed_ci_hi": fx["ci95"][1],
         **{f"test_log_loss_{k}": x for k, x in s["test_log_loss"].items()},
         "test_log_loss_hmm": float(np.concatenate([w["ll"]["hmm"][w["test"]] for w in wins.values()]).mean()),
         "validation_selected_rho": best_rho, "players": s["players"], "players_in_both_windows": both,
         "players_in_h6_cohort": in_h6, "players_also_at_25nl": int(at25), "test_decisions": s["test_decisions"],
         "players_better": s["robustness"]["players_a_better"], "sign_test_p": s["robustness"]["sign_test_p"],
         "leave_one_out_min": s["robustness"]["leave_one_out_min"],
         "leave_one_out_max": s["robustness"]["leave_one_out_max"],
         "long_window_players": sl["players"], "long_window_test_decisions": sl["test_decisions"],
         "long_window_hybrid_minus_static": sl["minus_static"]["switching"]["mean_diff"],
         "long_window_share_earlier_hands_only": sl["share_of_gain"]["across_hands_only"]["ratio"],
         "long_window_share_fixed_type": sl["share_of_gain"]["fixed_type"]["ratio"],
         "H7": v["H7"], "H8": v["H8"], "H9": v["H9"]},
        tables={"comparisons": comparisons, "decomposition": _variant_rows(s, "7-18 July"),
                "windows": windows,
                "by_window": [r for name, sw in per.items() for r in _variant_rows(sw, name)],
                "long_window": _variant_rows(sl, "7-20 July (7/1/6 days)"),
                "rho_grid": grid,
                "hmm_states": [{"window": name, **r} for name, w in wins.items() for r in w["hmm_states"]],
                "per_player": sorted(s["robustness"]["per_player"], key=lambda r: r["mean_diff"])},
        config={"pre_registration": "docs/PREREGISTRATION_DECOMPOSITION.md",
                "stake": "PokerStars $0.25/$0.50 6-max, 7-12 and 13-18 July 2009 (secondary: 7-20 July)",
                "windows": "each: train 3 days, validation 1, test 2; warm >= 300 hands in train and test",
                "static": "kappa 8", "hmm": "K=6, sticky 50, 40 iterations, 2 restarts, tol 2e-6, refitted per window",
                "rho": RHO, "bootstrap": f"{N_BOOT} player resamples, seed {SEED}",
                "decision_rules": {"H7": f"CI below 0 and mean <= -{MIN_GAIN}",
                                   "H8": f"share CI lower bound >= {MIN_SHARE_LO} (opposite: upper bound < "
                                         f"{OPPOSITE_SHARE_HI})",
                                   "H9": f"switching minus fixed CI below 0 and share needing switching >= "
                                         f"{MIN_SWITCH_SHARE}",
                                   "gate": "H8 and H9 are not evaluable unless the H7 interval lies below 0"}},
        seeds=[SEED], data_provenance=hq.provenance(), oos=True,
        headline=(f"Where the hybrid's gain comes from, on 7-18 July hands no analysis had used: hybrid minus static "
                  f"{h7['mean_diff']:+.4f} (95% CI {h7['ci95'][0]:+.4f} to {h7['ci95'][1]:+.4f}); earlier hands alone "
                  f"keep {sh['across_hands_only']['ratio']:.0%} of the gain (CI {sh['across_hands_only']['ci95'][0]:.0%} "
                  f"to {sh['across_hands_only']['ci95'][1]:.0%}); one fixed state per player keeps "
                  f"{sh['fixed_type']['ratio']:.0%}."),
        verdict=verdict)
    log(f"done in {time.time() - t0:.0f}s")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="re-run 1-6 July and compare with the H6 record")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    check(a.processed) if a.check else run(a.processed)
