"""H10-H13: one fixed state per player with its own tilt, tested on an untouched stake, PokerStars $1/$2 in July 2009
(docs/PREREGISTRATION_FIXED_TYPE.md).

    python -m mindreader.datasets.phh_build --source handhq200             # build the stake: 6-max tables only
    python -m mindreader.experiments.replication_fixed_type --check        # $0.25/$0.50 7-18 July (already used): must
                                                                           # reproduce REP-DECOMP-50NL and EXP-FIXED-SHARE
    python -m mindreader.experiments.replication_fixed_type                # the pre-registered test
    python -m mindreader.experiments.replication_fixed_type --window W1    # one window only (parallel processes); the
                                                                           # full run then reuses the cached windows

After H9, the exploratory EXP-FIXED-SHARE found that one fixed state per player keeps 78-86% of the hybrid's gain at
every stake when its tilt is chosen for it (rho = 0.25, the validation choice everywhere) instead of borrowed from the
switching hybrid (rho = 0.5), and that players with longer histories gain less from that pooling. This module tests
both on hands no analysis has used: three consecutive 6-day windows of the $1/$2 stake (1-6, 7-12 and 13-18 July), each
with exactly the H6 rules (train 3 days, validation 1, test 2; warm >= 300 hands in train and in test; static kappa 8;
HMM K = 6, sticky 50, refitted per window). Test decisions of all windows are pooled and every interval resamples
players (by name, across windows). Nothing is tuned on this stake.

Each window's per-decision losses are cached in data/cache/rep_fixed_type/ with the git commit that computed them; a
run uses a cached window only if it was computed by the current, clean commit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from ..bayes.hierarchical import smooth_tree
from ..datasets.handhq import DAY, HandHQ
from ..hmm.contextual import ContextualHMM
from ..models.dataset import group_of
from ..models.evaluation import cluster_bootstrap_diff, cluster_bootstrap_ratio, cluster_robustness, decision_logloss
from ..models.predictive import StaticModel, renormalise
from .exploratory_fixed_share import state_structure
from .exploratory_real import hybrid_filter, hybrid_variants
from .registry import RESULTS, ROOT, _git_commit, _git_dirty, to_builtin, write_result
from .replication_decomposition import eligible

EXP_ID = "REP-FIXED-200NL"
SOURCE = "handhq200"
SEED = 20090723
RHO = 0.5                          # the switching hybrid, as in H6-H9
RHO_FIXED = 0.25                   # the fixed type's own tilt (EXP-FIXED-SHARE: the validation choice at every stake)
RHOS = (0.25, 0.5, 1.0)            # secondary grid for both the fixed type and the switching hybrid
N_BOOT = 2000
SHORT = (3, 1, 2)                  # train, validation and test days: the H6 rules
WINDOWS = {"W1": (0, SHORT), "W2": (6 * DAY, SHORT), "W3": (12 * DAY, SHORT)}   # 1-6, 7-12, 13-18 July (ET)
LABELS = {"W1": "1-6 July", "W2": "7-12 July", "W3": "13-18 July"}
MIN_PLAYERS = 30                   # fewer distinct warm players over the windows: no test, every verdict not evaluable
MIN_GAIN = 0.002                   # H10: the hybrid's gain over static, nats per decision (H6, H7)
MIN_SHARE = 0.75                   # H11: point estimate of the share of the gain kept by the fixed type at rho 0.25
MIN_SHARE_LO = 0.5                 # H11: and the lower end of its 95% interval
OPPOSITE_SHARE_HI = 0.5            # H11 opposite: the upper end below one half
VARIANTS = ("switching", "across_hands_only", "within_hand_only", "fixed_type")  # rho 0.5, as in H7-H9
CHECK_SOURCE, CHECK_SEED, CHECK_WINDOWS = "handhq50", 20090718, ("W2", "W3")     # --check: the H7-H9 test windows
CACHE = ROOT / "data" / "cache" / "rep_fixed_type"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- one window
def run_window(hq: HandHQ, tree, index, t0: int, days=SHORT, seed: int = SEED) -> dict:
    """One window with the H6 rules, prepared and fitted exactly as replication_decomposition.run_window does (same
    draws, same HMM). Per-decision log-losses on all of the warm cohort's decisions in the window: the static model, the
    four H7-H9 variants at rho 0.5, the fixed type and the switching hybrid at every rho of RHOS, and the HMM alone;
    with validation, test and pre-test masks, the cohort counts and the HMM's state structure."""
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
    pre = ds.t < va1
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
        log(f"  {name}, rho {RHO:g}: test {ll[name][test].mean():.5f} (static {ll['static'][test].mean():.5f})")
    fixed = {**hmm, "A": np.eye(len(hmm["pi"]))}
    for rho in RHOS:
        if rho == RHO:
            ll[f"fixed_{rho:g}"], ll[f"switching_{rho:g}"] = ll["fixed_type"], ll["switching"]
            continue
        ll[f"fixed_{rho:g}"] = decision_logloss(hybrid_filter(ds, p_static, p_pop, fixed, rho), ds.action)
        ll[f"switching_{rho:g}"] = decision_logloss(hybrid_filter(ds, p_static, p_pop, hmm, rho), ds.action)
        log(f"  rho {rho:g}: fixed type test {ll[f'fixed_{rho:g}'][test].mean():.5f}, switching "
            f"{ll[f'switching_{rho:g}'][test].mean():.5f}")
    ll["hmm"] = decision_logloss(h.filter(ds)["pred"], ds.action)
    structure = state_structure(h, ds.subset(pre))
    log(f"  HMM alone test {ll['hmm'][test].mean():.5f}; between-player share {structure['between_player_share']:.3f}")
    return {"first_day": t0 // DAY + 1, "last_day": t_end // DAY, "days": list(days), "warm": int(len(warm)),
            "eligible": int(len(warm_pool)), "hmm_players": int(len(warm) + len(extra)), "decisions": int(len(ds)),
            "test_decisions": int(test.sum()), "hmm_decisions": int(len(hmm_ds)), "names": list(ds.names),
            "player_idx": ds.player.astype(np.int64), "val": val, "test": test, "pre": pre, "ll": ll,
            "hmm_states": h.state_profiles(), "fit_iterations": h.fit_info["iterations"], "structure": structure}


# ------------------------------------------------------------------------------------------------- window cache
def _stem(source: str, seed: int, name: str):
    return CACHE / f"{source}_{seed}_{name}"


def _cached(source: str, seed: int, name: str) -> bool:
    stem = _stem(source, seed, name)
    meta, arr = stem.with_suffix(".json"), stem.with_suffix(".npz")
    if not (meta.exists() and arr.exists()):
        return False
    m = json.loads(meta.read_text(encoding="utf-8"))
    return m.get("git_commit") == _git_commit() and m.get("git_dirty") is False


def compute_window(processed: str, source: str, name: str, seed: int, fresh: bool = False) -> None:
    """Fit one window and cache its per-decision losses (atomic write, stamped with the commit)."""
    if not fresh and _cached(source, seed, name):
        log(f"{source} {name}: cached for this commit, skipped")
        return
    t = time.time()
    hq = HandHQ(processed, source)
    tree, index = hq.tree()
    w = run_window(hq, tree, index, *WINDOWS[name], seed=seed)
    arrays = {f"ll_{k}": v for k, v in w["ll"].items()}
    arrays.update(player_idx=w["player_idx"], val=w["val"], test=w["test"], pre=w["pre"])
    meta = {k: v for k, v in w.items() if k not in ("ll", "player_idx", "val", "test", "pre")}
    meta.update(source=source, seed=seed, window=name, seconds=round(time.time() - t, 1), git_commit=_git_commit(),
                git_dirty=_git_dirty())
    CACHE.mkdir(parents=True, exist_ok=True)
    stem = _stem(source, seed, name)
    tmp = stem.parent / (stem.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, stem.with_suffix(".npz"))
    stem.with_suffix(".json").write_text(json.dumps(to_builtin(meta), indent=1), encoding="utf-8")
    log(f"{source} {name}: done in {time.time() - t:.0f}s")


def load_window(source: str, seed: int, name: str) -> dict:
    stem = _stem(source, seed, name)
    w = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(stem.with_suffix(".npz")) as z:
        w["ll"] = {k[3:]: z[k] for k in z.files if k.startswith("ll_")}
        for k in ("player_idx", "val", "test", "pre"):
            w[k] = z[k]
    w["player"] = np.asarray(w["names"], dtype=object)[w["player_idx"]]
    return w


def window(processed: str, source: str, name: str, seed: int, fresh: bool = False) -> dict:
    compute_window(processed, source, name, seed, fresh)
    return load_window(source, seed, name)


# ------------------------------------------------------------------------------------------------- statistics
def history_thirds(wins: list[dict], key: str, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """Do players with longer histories gain less from pooling? Units are player-windows; a unit's history is its number
    of decisions in the window's training and validation days. Units are split into thirds at the 1/3 and 2/3 quantiles
    of history length (a unit on a cut goes to the lower third). A third's pooling is the decision-weighted mean of
    (L_key - L_static) over its test decisions. The statistic is pooling(longest third) - pooling(shortest third), with
    a 95% interval from resampling players: all of a player's units move together, and the resamples are those of
    cluster_bootstrap_diff for the same clusters and seed."""
    pre_u, unit, cl, diff, off = [], [], [], [], 0
    for w in wins:
        k = len(w["names"])
        pre_u.append(np.bincount(w["player_idx"][w["pre"]], minlength=k))
        t = w["test"]
        unit.append(w["player_idx"][t] + off)
        cl.append(np.asarray(w["player"])[t])
        diff.append(w["ll"][key][t] - w["ll"]["static"][t])
        off += k
    pre, unit, cl, diff = (np.concatenate(x) for x in (pre_u, unit, cl, diff))
    has_test = np.bincount(unit, minlength=len(pre)) > 0
    edges = np.quantile(pre[has_test], [1 / 3, 2 / 3])
    third = np.digitize(pre, edges, right=True)
    g = third[unit]
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    S, N = np.zeros((G, 3)), np.zeros((G, 3))
    np.add.at(S, (inv, g), diff)
    np.add.at(N, (inv, g), 1.0)
    picks = np.random.default_rng(seed).integers(0, G, size=(n_boot, G))
    with np.errstate(divide="ignore", invalid="ignore"):
        bm = S[picks].sum(axis=1) / N[picks].sum(axis=1)
    d = bm[:, 2] - bm[:, 0]
    d = d[np.isfinite(d)]
    means = S.sum(axis=0) / N.sum(axis=0)
    rows = []
    for j in range(3):
        sel = has_test & (third == j)
        rows.append({"third": j + 1, "units": int(sel.sum()), "history_min": int(pre[sel].min()),
                     "history_median": float(np.median(pre[sel])), "history_max": int(pre[sel].max()),
                     "test_decisions": int(N[:, j].sum()), "pooling": float(means[j])})
    return {"key": key, "thirds": rows, "longest_minus_shortest": float(means[2] - means[0]),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "resamples_used": int(len(d)), "players": int(G), "units": int(has_test.sum())}


def summarise(wins: list[dict], seed: int = SEED) -> dict:
    """Pooled test-decision statistics over windows; clusters are players (by name, across windows)."""
    cl = np.concatenate([np.asarray(w["player"])[w["test"]] for w in wins])
    L = {k: np.concatenate([w["ll"][k][w["test"]] for w in wins]) for k in wins[0]["ll"]}
    st, sw, f25, f50 = L["static"], L["switching"], L[f"fixed_{RHO_FIXED:g}"], L["fixed_type"]

    def diff(a, b):
        return cluster_bootstrap_diff(a, b, cl, N_BOOT, seed)

    def share(m):
        return cluster_bootstrap_ratio(st - m, st - sw, cl, N_BOOT, seed)

    return {
        "test_log_loss": {k: float(v.mean()) for k, v in L.items()},
        "H10": diff(sw, st),
        "H11": share(f25),
        "H12": diff(f25, f50),
        "H13": history_thirds(wins, "fixed_type", seed),
        "minus_static": {k: diff(L[k], st) for k in (*VARIANTS, f"fixed_{RHO_FIXED:g}", "hmm")},
        "share_of_gain": {"fixed_rho0.5": share(f50), "across_hands_only": share(L["across_hands_only"]),
                          "within_hand_only": share(L["within_hand_only"])},
        "switching_minus_fixed": {"rho0.25": diff(sw, f25), "rho0.5": diff(sw, f50)},
        "thirds_rho0.25": history_thirds(wins, f"fixed_{RHO_FIXED:g}", seed),
        "robustness": cluster_robustness(sw, st, cl),
        "players": int(len(np.unique(cl))), "test_decisions": int(len(cl)),
    }


def verdicts(s: dict | None) -> dict:
    """The pre-registered decision rules (docs/PREREGISTRATION_FIXED_TYPE.md). s is None when fewer than MIN_PLAYERS
    warm players qualified: then nothing is evaluable."""
    if s is None:
        return {h: "not evaluable" for h in ("H10", "H11", "H12", "H13")}
    h10 = s["H10"]
    gain = h10["ci95"][1] < 0
    if gain and h10["mean_diff"] <= -MIN_GAIN:
        v10 = "supported"
    elif h10["ci95"][0] > 0:
        v10 = "opposite direction"
    else:
        v10 = "not supported"
    sh = s["H11"]
    if not gain:
        v11 = "not evaluable"
    elif sh["ratio"] >= MIN_SHARE and sh["ci95"][0] >= MIN_SHARE_LO:
        v11 = "supported"
    elif sh["ci95"][1] < OPPOSITE_SHARE_HI:
        v11 = "opposite direction"
    else:
        v11 = "not supported"
    d12 = s["H12"]
    if not gain:
        v12 = "not evaluable"
    elif d12["ci95"][1] < 0:
        v12 = "supported"
    elif d12["ci95"][0] > 0:
        v12 = "opposite direction"
    else:
        v12 = "not supported"
    d13 = s["H13"]
    if not gain:
        v13 = "not evaluable"
    elif d13["ci95"][0] > 0:
        v13 = "supported"
    elif d13["ci95"][1] < 0:
        v13 = "opposite direction"
    else:
        v13 = "not supported"
    return {"H10": v10, "H11": v11, "H12": v12, "H13": v13}


def _fmt(c: dict) -> str:
    return f"{c['mean_diff']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]"


def _pct(r: dict) -> str:
    return f"{r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"


def _print_summary(name: str, s: dict, v: dict) -> None:
    log(f"{name}: {s['players']} players, {s['test_decisions']:,} test decisions")
    log(f"  H10 hybrid (rho {RHO:g}) minus static {_fmt(s['H10'])}")
    log(f"  H11 share of the gain kept by the fixed type at rho {RHO_FIXED:g}: {_pct(s['H11'])} (at rho {RHO:g}: "
        f"{_pct(s['share_of_gain']['fixed_rho0.5'])})")
    log(f"  H12 fixed type rho {RHO_FIXED:g} minus rho {RHO:g}: {_fmt(s['H12'])}")
    h = s["H13"]
    log(f"  H13 pooling by history third (rho {RHO:g}): " + ", ".join(
        f"{r['pooling']:+.5f} (median {r['history_median']:.0f})" for r in h["thirds"])
        + f"; longest minus shortest {h['longest_minus_shortest']:+.5f} [{h['ci95'][0]:+.5f}, {h['ci95'][1]:+.5f}]")
    log(f"  switching minus fixed type: rho {RHO_FIXED:g} {_fmt(s['switching_minus_fixed']['rho0.25'])}, rho {RHO:g} "
        f"{_fmt(s['switching_minus_fixed']['rho0.5'])}; HMM alone minus static {_fmt(s['minus_static']['hmm'])}")
    log(f"  H10 {v['H10']} | H11 {v['H11']} | H12 {v['H12']} | H13 {v['H13']}")


def _variant_rows(s: dict, label: str) -> list[dict]:
    rows = []
    shares = {"fixed_type": s["share_of_gain"]["fixed_rho0.5"], f"fixed_{RHO_FIXED:g}": s["H11"],
              "across_hands_only": s["share_of_gain"]["across_hands_only"],
              "within_hand_only": s["share_of_gain"]["within_hand_only"]}
    for k in (*VARIANTS, f"fixed_{RHO_FIXED:g}", "hmm"):
        c = s["minus_static"][k]
        r = shares.get(k)
        rows.append({"window": label, "model": k, "rho": None if k == "hmm" else (RHO_FIXED if k.startswith("fixed_0")
                                                                                 else RHO),
                     "test_log_loss": s["test_log_loss"][k], "mean_diff": c["mean_diff"], "ci95": c["ci95"],
                     "share_of_gain": 1.0 if k == "switching" else (r["ratio"] if r else None),
                     "share_ci95": [1.0, 1.0] if k == "switching" else (r["ci95"] if r else None),
                     "players": c["players"], "decisions": c["decisions"]})
    return rows


def _rho_grid(wins: list[dict]) -> list[dict]:
    out = []
    for model in ("fixed", "switching"):
        for rho in RHOS:
            k = f"{model}_{rho:g}"
            v = np.concatenate([w["ll"][k][w["val"]] for w in wins])
            t = np.concatenate([w["ll"][k][w["test"]] for w in wins])
            out.append({"model": "fixed type" if model == "fixed" else "switching hybrid", "rho": rho,
                        "val_log_loss": float(v.mean()), "test_log_loss": float(t.mean())})
    return out


def _csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _comparisons(s: dict, v: dict) -> list[dict]:
    h13 = s["H13"]
    return [
        {"comparison": "H10_hybrid_rho0.5_vs_static", **s["H10"], "verdict": v["H10"]},
        {"comparison": "H11_share_of_gain_kept_by_fixed_type_rho0.25", "mean_diff": s["H11"]["ratio"],
         "ci95": s["H11"]["ci95"], "p_value": None, "players": s["players"], "decisions": s["test_decisions"],
         "verdict": v["H11"]},
        {"comparison": "H12_fixed_type_rho0.25_vs_rho0.5", **s["H12"], "verdict": v["H12"]},
        {"comparison": "H13_pooling_longest_minus_shortest_history_third", "mean_diff": h13["longest_minus_shortest"],
         "ci95": h13["ci95"], "p_value": None, "players": h13["players"], "decisions": s["test_decisions"],
         "verdict": v["H13"]},
        {"comparison": "share_of_gain_kept_by_fixed_type_rho0.5", "mean_diff": s["share_of_gain"]["fixed_rho0.5"]["ratio"],
         "ci95": s["share_of_gain"]["fixed_rho0.5"]["ci95"], "p_value": None, "players": s["players"],
         "decisions": s["test_decisions"]},
        {"comparison": "switching_vs_fixed_type_rho0.25", **s["switching_minus_fixed"]["rho0.25"]},
        {"comparison": "switching_vs_fixed_type_rho0.5", **s["switching_minus_fixed"]["rho0.5"]},
        {"comparison": "hmm_alone_vs_static", **s["minus_static"]["hmm"]},
    ]


def _history_rows(s: dict, label: str) -> list[dict]:
    return [{"window": label, "rho": rho, **r} for rho, key in ((RHO, "H13"), (RHO_FIXED, "thirds_rho0.25"))
            for r in s[key]["thirds"]]


# ------------------------------------------------------------------------------------------------- the check
def check(processed: str = "data/processed", fresh: bool = False) -> dict:
    """$0.25/$0.50 7-12 and 13-18 July with the H7-H9 seed: the static model, the four variants and the fixed type at
    rho 0.25 must reproduce REP-DECOMP-50NL and EXP-FIXED-SHARE to 1e-10. Then the H10-H13 statistics on those
    (already used) days, the reference values the pre-registration quotes."""
    wins = [window(processed, CHECK_SOURCE, n, CHECK_SEED, fresh) for n in CHECK_WINDOWS]
    s = summarise(wins, seed=CHECK_SEED)
    dec = json.loads((RESULTS / "REP-DECOMP-50NL" / "result.json").read_text(encoding="utf-8"))["metrics"]
    bw = {(r["window"], r["variant"]): float(r["test_log_loss"])
          for r in _csv(RESULTS / "REP-DECOMP-50NL" / "by_window.csv")}
    fs = json.loads((RESULTS / "EXP-FIXED-SHARE" / "result.json").read_text(encoding="utf-8"))["metrics"]
    pairs = [("REP-DECOMP-50NL static, pooled test", dec["test_log_loss_static"], s["test_log_loss"]["static"])]
    for k in VARIANTS:
        pairs.append((f"REP-DECOMP-50NL {k}, pooled test", dec[f"test_log_loss_{k}"], s["test_log_loss"][k]))
        for n, w in zip(CHECK_WINDOWS, wins):
            pairs.append((f"REP-DECOMP-50NL {k}, {n} test", bw[(n, k)], float(w["ll"][k][w["test"]].mean())))
    pairs += [("EXP-FIXED-SHARE share kept by the fixed type, rho 0.25", fs["rho_share_w23"], s["H11"]["ratio"]),
              ("EXP-FIXED-SHARE share kept by the fixed type, rho 0.5", fs["share_fixed_w23"],
               s["share_of_gain"]["fixed_rho0.5"]["ratio"])]
    hist = {int(r["third"]): float(r["fixed_minus_static"]) for r in _csv(RESULTS / "EXP-FIXED-SHARE" / "by_history.csv")
            if r["stake"] == "$0.25/$0.50, 7-18 July"}
    for r in s["H13"]["thirds"]:
        pairs.append((f"EXP-FIXED-SHARE pooling, history third {r['third']}", hist[r["third"]], r["pooling"]))
    checks = []
    for name, rec, now in pairs:
        d = abs(float(rec) - float(now))
        checks.append({"check": name, "recorded": float(rec), "now": float(now), "abs_diff": d, "ok": bool(d <= 1e-10)})
        log(f"  check {name}: recorded {float(rec):.12f}, now {float(now):.12f}, |diff| {d:.1e}")
    ok = all(c["ok"] for c in checks)
    v = verdicts(s)
    _print_summary("$0.25/$0.50 7-18 July (already used; reference only)", s, v)
    out = {"what": "H10-H13 statistics on $0.25/$0.50 7-18 July (the H7-H9 windows, already analysed), computed while "
                   "writing docs/PREREGISTRATION_FIXED_TYPE.md, before the $1/$2 hands were downloaded",
           "reproduces_records": ok, "checks": checks, "players": s["players"], "test_decisions": s["test_decisions"],
           "H10_hybrid_minus_static": s["H10"], "H11_share_fixed_rho0.25": s["H11"],
           "H12_fixed_rho0.25_minus_rho0.5": s["H12"], "H13_history": s["H13"],
           "share_fixed_rho0.5": s["share_of_gain"]["fixed_rho0.5"], "thirds_rho0.25": s["thirds_rho0.25"],
           "switching_minus_fixed": s["switching_minus_fixed"], "rho_grid": _rho_grid(wins),
           "verdicts_if_these_were_the_test_data": v,
           "git_commit": _git_commit(), "git_dirty": _git_dirty()}
    path = RESULTS / EXP_ID / "reference_50nl_7-18_july.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(out), indent=1), encoding="utf-8")
    log(f"reproduces the records: {ok}; wrote {path}")
    if not ok:
        raise SystemExit("the window code does not reproduce REP-DECOMP-50NL / EXP-FIXED-SHARE")
    return out


# ------------------------------------------------------------------------------------------------- the test
def eligibility(hq: HandHQ) -> dict:
    out = {}
    for name, (t0, days) in WINDOWS.items():
        pool, hp = eligible(hq, t0, days)
        out[name] = {"eligible": [str(p) for p in pool],
                     "others_200": int(((hp.train >= 200) & ~hp.player.isin(pool)).sum())}
    return out


def _also_at(processed: str, source: str, players: list[str]) -> int | None:
    try:
        hq = HandHQ(processed, source)
    except FileNotFoundError:
        return None
    hq.con.execute("CREATE OR REPLACE TEMP TABLE w(player VARCHAR)")
    hq.con.executemany("INSERT INTO w VALUES (?)", [(p,) for p in players])
    return int(hq.con.execute("SELECT COUNT(DISTINCT player) FROM d WHERE player IN (SELECT player FROM w)").fetchone()[0])


def run(processed: str = "data/processed", fresh: bool = False) -> dict:
    t0 = time.time()
    hq = HandHQ(processed, SOURCE)
    el = eligibility(hq)
    distinct = sorted(set().union(*(set(e["eligible"]) for e in el.values())))
    for name, e in el.items():
        log(f"{name} ({LABELS[name]}): {len(e['eligible'])} eligible warm players, {e['others_200']} others with >= 200 "
            f"training hands")
    config = {"pre_registration": "docs/PREREGISTRATION_FIXED_TYPE.md",
              "stake": "PokerStars $1/$2 6-max, 1-6, 7-12 and 13-18 July 2009",
              "windows": "each: train 3 days, validation 1, test 2; warm >= 300 hands in train and test (300 sampled if "
                         "more); HMM training players: warm + others with >= 200 training hands, to 600",
              "static": "kappa 8", "hmm": "K=6, sticky 50, 40 iterations, 2 restarts, tol 2e-6, refitted per window",
              "rho_switching": RHO, "rho_fixed_type": RHO_FIXED, "rho_grid_secondary": list(RHOS),
              "bootstrap": f"{N_BOOT} player resamples, seed {SEED}", "min_players": MIN_PLAYERS,
              "decision_rules": {"H10": f"CI below 0 and mean <= -{MIN_GAIN}",
                                 "H11": f"share point estimate >= {MIN_SHARE} and CI lower bound >= {MIN_SHARE_LO} "
                                        f"(opposite: upper bound < {OPPOSITE_SHARE_HI})",
                                 "H12": "CI of L_fixed(rho 0.25) - L_fixed(rho 0.5) below 0 (opposite: above 0)",
                                 "H13": "CI of pooling(longest third) - pooling(shortest third) above 0 (opposite: "
                                        "below 0)",
                                 "gate": "H11-H13 are not evaluable unless the H10 interval lies below 0"}}
    if len(distinct) < MIN_PLAYERS:
        v = verdicts(None)
        log(f"only {len(distinct)} distinct warm players (< {MIN_PLAYERS}): no test")
        return write_result(
            EXP_ID, "Confirmatory test of the fixed type with its own tilt ($1/$2, 1-18 July)", "RQ2", "historical-oos",
            {"players": len(distinct), **v}, tables={"windows": [{"window": n, "eligible": len(e["eligible"]),
                                                                  "others_200": e["others_200"]} for n, e in el.items()]},
            config=config, seeds=[SEED], data_provenance=hq.provenance(), oos=True,
            headline=f"Only {len(distinct)} warm players qualified on $1/$2 (the plan needs {MIN_PLAYERS}): no test.",
            verdict="; ".join(f"{h} {x}" for h, x in v.items()))

    names = [n for n, e in el.items() if e["eligible"]]
    wins = {n: window(processed, SOURCE, n, SEED, fresh) for n in names}
    W = list(wins.values())
    s = summarise(W)
    v = verdicts(s)
    _print_summary("H10-H13, $1/$2 " + ", ".join(LABELS[n] for n in names) + " pooled", s, v)
    per = {n: summarise([w]) for n, w in wins.items()}
    for n, sw in per.items():
        _print_summary(f"secondary: {n} ({LABELS[n]}) alone", sw, verdicts(sw))
    grid = _rho_grid(W)
    best = {m: min((r for r in grid if r["model"] == m), key=lambda r: r["val_log_loss"])["rho"]
            for m in ("fixed type", "switching hybrid")}
    warm_all = sorted(set().union(*(set(np.asarray(w["names"]).tolist()) for w in W)))
    multi = sum(1 for p in warm_all if sum(p in set(w["names"]) for w in W) > 1)
    at50, at25 = _also_at(processed, "handhq50", warm_all), _also_at(processed, "handhq", warm_all)
    log(f"players: {len(warm_all)} distinct ({multi} in more than one window), {at50} also at $0.25/$0.50, {at25} also at "
        f"$0.10/$0.25; validation-selected rho: fixed type {best['fixed type']:g}, switching {best['switching hybrid']:g}")

    h10, h11, h12, h13 = s["H10"], s["H11"], s["H12"], s["H13"]
    windows = [{"window": n, "days": LABELS[n], "eligible": len(el[n]["eligible"]), "others_200": el[n]["others_200"],
                "warm_players": w["warm"], "hmm_players": w["hmm_players"], "hmm_decisions": w["hmm_decisions"],
                "decisions": w["decisions"], "test_decisions": w["test_decisions"],
                "hmm_fit_iterations": w["fit_iterations"], "git_commit": w["git_commit"], "git_dirty": w["git_dirty"]}
               for n, w in wins.items()]
    windows += [{"window": n, "days": LABELS[n], "eligible": 0, "others_200": el[n]["others_200"]}
                for n in WINDOWS if n not in wins]
    structure = [{"window": n, **{k: w["structure"][k] for k in ("between_player_share", "modal_state_share", "players",
                                                                 "hands")},
                  "median_expected_duration_hands": float(np.median(w["structure"]["expected_duration"]))}
                 for n, w in wins.items()]
    per_player = []
    for n, w in wins.items():
        k = len(w["names"])
        t, p = w["test"], w["player_idx"]
        nt = np.bincount(p[t], minlength=k)
        npre = np.bincount(p[w["pre"]], minlength=k)
        gp = {key: np.bincount(p[t], weights=(w["ll"]["static"] - w["ll"][key])[t], minlength=k)
              for key in ("switching", "fixed_type", f"fixed_{RHO_FIXED:g}")}
        for i in np.flatnonzero(nt):
            per_player.append({"window": n, "player": str(w["names"][i]), "pre_test_decisions": int(npre[i]),
                               "test_decisions": int(nt[i]), "hybrid_gain": float(gp["switching"][i] / nt[i]),
                               "fixed_gain_rho0.5": float(gp["fixed_type"][i] / nt[i]),
                               "fixed_gain_rho0.25": float(gp[f"fixed_{RHO_FIXED:g}"][i] / nt[i])})
    commits = sorted({w["git_commit"] for w in W})
    rec = write_result(
        EXP_ID, "Confirmatory test of the fixed type with its own tilt ($1/$2, 1-18 July)", "RQ2", "historical-oos",
        {"hybrid_minus_static": h10["mean_diff"], "ci_lo": h10["ci95"][0], "ci_hi": h10["ci95"][1],
         "p_value": h10["p_value"], "share_fixed_rho025": h11["ratio"], "share_ci_lo": h11["ci95"][0],
         "share_ci_hi": h11["ci95"][1], "share_den_nonpositive": h11["den_nonpositive_share"],
         "fixed025_minus_fixed05": h12["mean_diff"], "fixed025_minus_fixed05_ci_lo": h12["ci95"][0],
         "fixed025_minus_fixed05_ci_hi": h12["ci95"][1],
         "history_longest_minus_shortest": h13["longest_minus_shortest"], "history_ci_lo": h13["ci95"][0],
         "history_ci_hi": h13["ci95"][1],
         **{f"history_third{r['third']}_pooling": r["pooling"] for r in h13["thirds"]},
         **{f"history_third{r['third']}_median": r["history_median"] for r in h13["thirds"]},
         "share_fixed_rho05": s["share_of_gain"]["fixed_rho0.5"]["ratio"],
         "share_fixed_rho05_ci_lo": s["share_of_gain"]["fixed_rho0.5"]["ci95"][0],
         "share_fixed_rho05_ci_hi": s["share_of_gain"]["fixed_rho0.5"]["ci95"][1],
         "share_earlier_hands_only": s["share_of_gain"]["across_hands_only"]["ratio"],
         "pooling_rho025": s["minus_static"][f"fixed_{RHO_FIXED:g}"]["mean_diff"],
         "pooling_rho05": s["minus_static"]["fixed_type"]["mean_diff"],
         "switching_minus_fixed_rho025": s["switching_minus_fixed"]["rho0.25"]["mean_diff"],
         "switching_minus_fixed_rho05": s["switching_minus_fixed"]["rho0.5"]["mean_diff"],
         "hmm_minus_static": s["minus_static"]["hmm"]["mean_diff"],
         **{f"test_log_loss_{k}": x for k, x in s["test_log_loss"].items()},
         "validation_selected_rho_fixed": best["fixed type"], "validation_selected_rho_switching": best["switching hybrid"],
         "players": s["players"], "test_decisions": s["test_decisions"], "players_in_several_windows": multi,
         "players_also_at_50nl": at50, "players_also_at_25nl": at25,
         "players_better": s["robustness"]["players_a_better"], "sign_test_p": s["robustness"]["sign_test_p"],
         "leave_one_out_min": s["robustness"]["leave_one_out_min"],
         "leave_one_out_max": s["robustness"]["leave_one_out_max"], **v},
        tables={"comparisons": _comparisons(s, v), "models": _variant_rows(s, "pooled"), "windows": windows,
                "by_window": [r for n, sw in per.items() for r in _variant_rows(sw, n)],
                "history": _history_rows(s, "pooled"), "rho_grid": grid, "state_structure": structure,
                "hmm_states": [{"window": n, **r} for n, w in wins.items() for r in w["hmm_states"]],
                "per_player": per_player,
                "player_signs": sorted(s["robustness"]["per_player"], key=lambda r: r["mean_diff"])},
        config={**config, "window_commits": commits}, seeds=[SEED], data_provenance=hq.provenance(), oos=True,
        headline=(f"On $1/$2 hands no analysis had used: hybrid minus static {h10['mean_diff']:+.4f} (95% CI "
                  f"{h10['ci95'][0]:+.4f} to {h10['ci95'][1]:+.4f}); with rho 0.25 one fixed state per player keeps "
                  f"{h11['ratio']:.0%} of the gain (CI {h11['ci95'][0]:.0%} to {h11['ci95'][1]:.0%}); fixed type rho "
                  f"0.25 minus rho 0.5 {h12['mean_diff']:+.4f} (CI {h12['ci95'][0]:+.4f} to {h12['ci95'][1]:+.4f}); "
                  f"pooling, longest minus shortest history third {h13['longest_minus_shortest']:+.4f} (CI "
                  f"{h13['ci95'][0]:+.4f} to {h13['ci95'][1]:+.4f})."),
        verdict="; ".join(f"{h} {x}" for h, x in v.items()))
    log(f"done in {time.time() - t0:.0f}s")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="$0.25/$0.50 7-18 July: reproduce the records, write references")
    ap.add_argument("--window", nargs="+", choices=list(WINDOWS), help="compute and cache these windows only")
    ap.add_argument("--fresh", action="store_true", help="ignore cached windows")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    if a.check:
        check(a.processed, a.fresh)
    elif a.window:
        hq_ = HandHQ(a.processed, SOURCE)
        el_ = eligibility(hq_)
        for n_ in a.window:
            if el_[n_]["eligible"]:
                compute_window(a.processed, SOURCE, n_, SEED, a.fresh)
            else:
                log(f"{n_}: no eligible warm players; nothing to compute")
    else:
        run(a.processed, a.fresh)
