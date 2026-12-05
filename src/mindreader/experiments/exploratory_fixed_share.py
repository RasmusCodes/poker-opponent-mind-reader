"""EXP-FIXED-SHARE: why did one fixed state per player keep so little of the hybrid's gain at $0.10/$0.25?

Exploratory, NOT pre-registered. Designed on 5 December 2026, after the H7-H9 result was known; every check below was
chosen before any of them was run. At $0.10/$0.25 (EXP-HYBRID: 300 players, test days 5-6 July, the main study's HMM)
the fixed-type variant of the hybrid kept 18% of the hybrid's gain over the static model; at $0.25/$0.50 it kept 42%
(1-6 July, 33 players) and 69% (7-18 July, 75 players; H9). The checks:

  as tested  the share and its two parts at each stake, with player-cluster intervals and the differences between
             stakes. Pooling = fixed type minus static (one state per player, shared across situations); switching =
             the switching hybrid minus the fixed type;
  swap       each stake's HMM on the other stake's players (situations matched by path, the H6 transfer rule);
  thinning   keep a random 40% (about the $0.25/$0.50 density of decisions per player) or 20% of each $0.10/$0.25
             player's hands, whole hands only, and score again with the same HMM;
  history    players split into thirds by the number of decisions they had before the test days;
  rho        rho chosen on validation for the fixed type;
  seeds      every HMM refitted with two other EM seeds;
  types      states fitted as fixed types (a K = 6 mixture: A = I during EM) instead of borrowing the switching states;
  states     expected durations, and how much of each HMM's state signal lies between players rather than within.

    python -m mindreader.experiments.exploratory_fixed_share                      # all parts, then the record
    python -m mindreader.experiments.exploratory_fixed_share --part base25 thin25 # some parts (parallel processes)
    python -m mindreader.experiments.exploratory_fixed_share --summarise          # the record from the cached parts

Parts cache their per-decision losses in data/cache/exp_fixed_share/ (stamped with the git commit); the $0.10/$0.25
parts take 10-30 minutes each and can run side by side, the $0.25/$0.50 part about 10 minutes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from ..bayes.hierarchical import smooth_tree
from ..datasets.handhq import DAY, PERIODS, HandHQ
from ..hmm.contextual import ContextualHMM
from ..models.dataset import group_of
from ..models.evaluation import cluster_bootstrap_diff, cluster_bootstrap_ratio, decision_logloss
from ..models.predictive import StaticModel, renormalise
from .exploratory_real import _load_hmm, hybrid_filter
from .real_handhq import SEED as SEED25
from .registry import RESULTS, ROOT, _git_commit, _git_dirty, to_builtin, write_result
from .replication_decomposition import H6_SEED, SEED as SEED50, SHORT, eligible
from .replication_hybrid import _transfer_tables

CACHE = ROOT / "data" / "cache" / "exp_fixed_share"
RHO = 0.5
RHOS = (0.25, 0.5, 1.0)
N_BOOT = 2000
WINDOWS = {"W1": (0, SHORT, H6_SEED), "W2": (6 * DAY, SHORT, SEED50), "W3": (12 * DAY, SHORT, SEED50)}
THIN = ((0.4, 0), (0.4, 1), (0.2, 0), (0.2, 1))        # (share of hands kept, draw); within a draw 20% is inside 40%
THIN_SEED = 20261205
SEED_OFFSETS = (1, 2)                                   # other EM seeds: each setting's seed plus these
PARTS = ("base25", "swap25", "thin25", "seeds25", "types25", "stake50")
P25, P1, P23 = "$0.10/$0.25, 5-6 July", "$0.25/$0.50, 5-6 July", "$0.25/$0.50, 7-18 July"
H25, H1, HOWN = "$0.10/$0.25 main study", "$0.25/$0.50, 1-6 July", "each window's own"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- building blocks
def map_hmm(src_keys, hmm: dict, dst_keys) -> tuple[dict, float]:
    """Carry an HMM's situation tables to another context tree: each cell takes the table of the same situation path,
    else of its deepest ancestor present in the source (the H6 transfer rule). Returns the tables and the share of
    cells matched exactly."""
    idx = {k: i for i, k in enumerate(src_keys)}
    rows = []
    for key in dst_keys:
        k = key
        while k not in idx and "|" in k:
            k = k.rsplit("|", 1)[0]
        rows.append(idx[k])
    rows = np.asarray(rows, dtype=np.int64)
    out = {"pi": np.asarray(hmm["pi"]), "A": np.asarray(hmm["A"]), "theta": np.asarray(hmm["theta"])[:, rows, :],
           "theta_pop": np.asarray(hmm["theta_pop"])[rows]}
    return out, float(np.mean([k in idx for k in dst_keys]))


def thin_mask(ds, q: float, seed: int) -> np.ndarray:
    """Keep each (player, hand) with probability q, whole hands only. With one seed, a smaller q keeps a subset."""
    step_of = ds.steps()[0]
    keep = np.random.default_rng(seed).random(int(step_of[-1]) + 1) < q
    return keep[step_of]


def draws(num, den, clusters, n_boot: int, seed: int) -> np.ndarray:
    """Resampled sum(num) / sum(den) over players: the same resamples as cluster_bootstrap_ratio (and, with den = 1,
    cluster_bootstrap_diff) for the same clusters and seed."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    sn = np.bincount(inv, weights=np.asarray(num, dtype=float))
    sd = np.bincount(inv, weights=np.asarray(den, dtype=float))
    picks = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return sn[picks].sum(axis=1) / sd[picks].sum(axis=1)


def compare(static, fixed, switching, clusters, seed: int) -> dict:
    """The hybrid's gain split into pooling (fixed type minus static) and switching (hybrid minus fixed type), and
    the share of the gain the fixed type keeps; player-cluster intervals from one set of resamples."""
    tot = cluster_bootstrap_diff(switching, static, clusters, N_BOOT, seed)
    pool = cluster_bootstrap_diff(fixed, static, clusters, N_BOOT, seed)
    sw = cluster_bootstrap_diff(switching, fixed, clusters, N_BOOT, seed)
    sh = cluster_bootstrap_ratio(static - fixed, static - switching, clusters, N_BOOT, seed)
    return {"players": tot["players"], "test_decisions": tot["decisions"],
            "hybrid_minus_static": tot["mean_diff"], "hybrid_ci95": tot["ci95"],
            "fixed_minus_static": pool["mean_diff"], "fixed_ci95": pool["ci95"],
            "switching_minus_fixed": sw["mean_diff"], "switching_minus_fixed_ci95": sw["ci95"],
            "share_fixed": sh["ratio"], "share_ci95": sh["ci95"], "share_den_nonpositive": sh["den_nonpositive_share"]}


def state_structure(h: ContextualHMM, ds) -> dict:
    """How much of an HMM's state signal lies between players. Smoothed state probabilities per hand on a cohort's
    hands; between-player share = hand-weighted variance of the players' mean probabilities over the total variance
    (both summed over states; 1 when every player keeps one state); modal share = a player's mean probability of
    their most likely state, averaged over players."""
    gamma = h.smooth(ds)
    sp = ds.steps()[1]
    G = int(sp.max()) + 1
    n = np.bincount(sp, minlength=G).astype(float)
    m = np.stack([np.bincount(sp, weights=gamma[:, k], minlength=G) for k in range(h.K)], axis=1)
    ok = n > 0
    m, n = m[ok] / n[ok, None], n[ok]
    mu = gamma.mean(axis=0)
    total = float(((gamma - mu) ** 2).mean(axis=0).sum())
    between = float((n[:, None] * (m - mu) ** 2).sum() / n.sum())
    return {"between_player_share": between / total if total > 0 else float("nan"),
            "modal_state_share": float(m.max(axis=1).mean()), "players": int(ok.sum()), "hands": int(n.sum()),
            "expected_duration": h.expected_duration().tolist(), "stationary": h.stationary().tolist()}


def _phi_pop(hq: HandHQ, where: str) -> np.ndarray:
    rows = hq.con.execute(f"SELECT family, action, bucket, COUNT(*) FROM d WHERE bucket >= 0 AND {where} "
                          f"GROUP BY family, action, bucket").fetchall()
    phi_c = np.ones((5, 3))
    for fam, act, b, n in rows:
        g = int(group_of(np.array([fam]), np.array([act]))[0])
        if g >= 0:
            phi_c[g, int(b)] += n
    return phi_c / phi_c.sum(axis=1, keepdims=True)


def _setting(hq, tree, ds, theta_pop, phi_pop, val, test, pre, hmm_ds=None, **info) -> dict:
    st = StaticModel(kappa=8.0)
    st.theta_pop = theta_pop
    p_static = st.predict_all(ds)
    return {"hq": hq, "tree": tree, "ds": ds, "theta_pop": theta_pop, "phi_pop": phi_pop, "val": val, "test": test,
            "pre": pre, "hmm_ds": hmm_ds, "p_static": p_static, "p_pop": renormalise(theta_pop[ds.leaf], ds.legal_matrix()),
            "ll_static": decision_logloss(p_static, ds.action), **info}


_MEMO: dict = {}


def setup25(processed: str, with_hmm_ds: bool = False) -> dict:
    """The main study's warm cohort at $0.10/$0.25 (the cohort of EXP-HYBRID): the seeded draws of
    real_handhq.run_models, including its cold-cohort draw so the stream stays aligned for the HMM training players."""
    for key in ((True,) if with_hmm_ds else (False, True)):
        if key in _MEMO:
            return _MEMO[key]
    hq = HandHQ(processed, "handhq")
    tree, index = hq.tree()
    rng = np.random.default_rng(SEED25)
    hp = hq.hands_per_period()
    warm_pool = np.sort(hp[(hp.train >= 300) & (hp.test >= 300)].player.to_numpy())
    cold_pool = np.sort(hp[(hp.train == 0) & (hp.test >= 200)].player.to_numpy())
    warm = rng.choice(warm_pool, size=min(300, len(warm_pool)), replace=False)
    rng.choice(cold_pool, size=min(300, len(cold_pool)), replace=False)
    other = np.sort(hp[(hp.train >= 200) & ~hp.player.isin(warm)].player.to_numpy())
    extra = rng.choice(other, size=max(0, 600 - len(warm)), replace=False)
    tr = PERIODS["train"]
    theta_pop = smooth_tree(hq.population_counts(tree, index, *tr), tree, kappa=8.0, root_kappa=1.0)
    phi_pop = _phi_pop(hq, f"t < {tr[1]}")
    ds, _ = hq.decisions(warm, tree=tree, index=index)
    hmm_ds = hq.decisions(np.concatenate([warm, extra]), 0, tr[1], tree=tree, index=index)[0] if with_hmm_ds else None
    val = (ds.t >= PERIODS["validation"][0]) & (ds.t < PERIODS["validation"][1])
    test = ds.t >= PERIODS["test"][0]
    log(f"$0.10/$0.25: warm {len(warm)} of {len(warm_pool)}, {len(ds):,} decisions (test {int(test.sum()):,})"
        + (f", HMM training {len(hmm_ds):,}" if with_hmm_ds else ""))
    S = _setting(hq, tree, ds, theta_pop, phi_pop, val, test, ds.t < PERIODS["test"][0], hmm_ds, name="25",
                 seed=SEED25, warm=len(warm), warm_pool=len(warm_pool), hmm_players=len(warm) + len(extra))
    _MEMO[with_hmm_ds] = S
    return S


def setup50(hq: HandHQ, tree, index, name: str, t0: int, days, seed: int) -> dict:
    """One $0.25/$0.50 window prepared exactly as replication_decomposition.run_window prepares it."""
    tr1, va1 = t0 + days[0] * DAY, t0 + (days[0] + days[1]) * DAY
    t_end = va1 + days[2] * DAY
    rng = np.random.default_rng(seed)
    warm_pool, hp = eligible(hq, t0, days)
    warm = rng.choice(warm_pool, size=min(300, len(warm_pool)), replace=False)
    other = np.sort(hp[(hp.train >= 200) & ~hp.player.isin(warm)].player.to_numpy())
    extra = rng.choice(other, size=max(0, min(len(other), 600 - len(warm))), replace=False)
    theta_pop = smooth_tree(hq.population_counts(tree, index, t0, tr1), tree, kappa=8.0, root_kappa=1.0)
    phi_pop = _phi_pop(hq, f"t >= {t0} AND t < {tr1}")
    ds, _ = hq.decisions(warm, t0, t_end, tree=tree, index=index)
    hmm_ds, _ = hq.decisions(np.concatenate([warm, extra]), t0, tr1, tree=tree, index=index)
    val = (ds.t >= tr1) & (ds.t < va1)
    test = (ds.t >= va1) & (ds.t < t_end)
    log(f"$0.25/$0.50 {name}: warm {len(warm)} of {len(warm_pool)}, {len(ds):,} decisions (test {int(test.sum()):,}), "
        f"HMM training {len(hmm_ds):,}")
    return _setting(hq, tree, ds, theta_pop, phi_pop, val, test, ds.t < va1, hmm_ds, name=name, seed=seed,
                    warm=len(warm), warm_pool=len(warm_pool), hmm_players=len(warm) + len(extra))


def fit_hmm(S: dict, seed: int, switching: bool = True) -> ContextualHMM:
    """The H6 recipe: K = 6, sticky 50, 40 EM iterations, 2 restarts, tol 2e-6, on the setting's HMM training set."""
    t = time.time()
    h = ContextualHMM(6, S["tree"], switching=switching, sticky=50.0, seed=seed)
    h.theta_pop, h.phi_pop = S["theta_pop"], S["phi_pop"]
    h.fit(S["hmm_ds"], n_iter=40, restarts=2, tol=2e-6)
    log(f"  {S['name']}: {'switching HMM' if switching else 'mixture (fixed types)'}, seed {seed}: "
        f"{h.fit_info['iterations']} iterations, {time.time() - t:.0f}s")
    return h


def tables(h: ContextualHMM) -> dict:
    return {"pi": h.pi, "A": h.A, "theta": h.theta, "theta_pop": h.theta_pop}


def hyb(S: dict, hmm: dict, fixed: bool = False, rho: float = RHO, p_pop=None) -> np.ndarray:
    """Per-decision log-loss of the hybrid (fixed: A = I, one state per player for the whole history)."""
    h = {**hmm, "A": np.eye(len(hmm["pi"]))} if fixed else hmm
    p = hybrid_filter(S["ds"], S["p_static"], S["p_pop"] if p_pop is None else p_pop, h, rho)
    return decision_logloss(p, S["ds"].action)


def _frame(S: dict) -> dict:
    return {"player": S["ds"].player.astype(np.int32), "test": S["test"], "val": S["val"], "pre": S["pre"]}


def _csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def references() -> dict:
    """Recorded numbers each part must reproduce before its new computations count."""
    eh = {r["variant"]: float(r["test_log_loss"]) for r in _csv(RESULTS / "EXP-HYBRID" / "decomposition.csv")}
    grid = {float(r["rho"]): float(r["test_log_loss"]) for r in _csv(RESULTS / "EXP-HYBRID" / "rho_grid.csv")}
    ms = {r["model"]: float(r["test_log_loss"]) for r in _csv(RESULTS / "RQ2-REAL" / "model_scores.csv")}
    w1 = json.loads((RESULTS / "REP-DECOMP-50NL" / "reference_1-6_july.json").read_text(encoding="utf-8"))
    w1v = {r["variant"]: float(r["test_log_loss"]) for r in w1["variants"]}
    h6 = json.loads((RESULTS / "REP-HYBRID-50NL" / "result.json").read_text(encoding="utf-8"))["metrics"]
    bw = {(r["window"], r["variant"]): float(r["test_log_loss"])
          for r in _csv(RESULTS / "REP-DECOMP-50NL" / "by_window.csv")}
    return {"25": {"static": grid[0.0], "switching": eh["switching"], "fixed": eh["fixed_type"],
                   "mixture": ms["mixture_K6"]},
            "W1": {"switching": w1v["switching"], "fixed": w1v["fixed_type"], "transfer": float(h6["test_log_loss_transfer"])},
            **{w: {"switching": bw[(w, "switching")], "fixed": bw[(w, "fixed_type")]} for w in ("W2", "W3")}}


def check(name: str, expected: float, got: float, tol: float = 1e-10, hard: bool = True) -> dict:
    diff = abs(float(got) - float(expected))
    ok = bool(diff <= tol)
    log(f"  check {name}: recorded {expected:.12f}, now {float(got):.12f}, |diff| {diff:.1e} {'ok' if ok else 'MISMATCH'}")
    if hard and not ok:
        raise SystemExit(f"reproduction check failed: {name}")
    return {"check": name, "recorded": float(expected), "now": float(got), "abs_diff": diff, "tolerance": tol, "ok": ok}


def saved_hmm25(S: dict) -> ContextualHMM:
    """The main study's selected HMM (RQ2-REAL hmm_model.json) as a model object, for smoothing."""
    m = json.loads((RESULTS / "RQ2-REAL" / "hmm_model.json").read_text(encoding="utf-8"))
    assert m["cells"] == S["tree"].keys, "saved HMM was fitted on a different context tree"
    h = ContextualHMM(6, S["tree"], sticky=50.0, switching=True)
    h.pi, h.A, h.theta, h.phi = (np.asarray(m[k]) for k in ("pi", "A", "theta", "phi"))
    h.theta_pop, h.phi_pop = S["theta_pop"], S["phi_pop"]
    return h


# ------------------------------------------------------------------------------------------------- parts
def part_base25(processed: str) -> tuple[dict, dict]:
    """$0.10/$0.25 as tested (reproduces EXP-HYBRID), the fixed type at every rho, and the HMM's state structure."""
    S = setup25(processed)
    ref = references()["25"]
    checks = [check("$0.10/$0.25 static, test", ref["static"], S["ll_static"][S["test"]].mean())]
    hmm = _load_hmm(S["tree"])
    out = {"static": S["ll_static"], "switching_0.5": hyb(S, hmm)}
    checks.append(check("$0.10/$0.25 hybrid, test", ref["switching"], out["switching_0.5"][S["test"]].mean()))
    for rho in RHOS:
        out[f"fixed_{rho:g}"] = hyb(S, hmm, fixed=True, rho=rho)
        log(f"  fixed type, rho {rho:g}: val {out[f'fixed_{rho:g}'][S['val']].mean():.5f} "
            f"test {out[f'fixed_{rho:g}'][S['test']].mean():.5f}")
    checks.append(check("$0.10/$0.25 fixed type, test", ref["fixed"], out["fixed_0.5"][S["test"]].mean()))
    structure = state_structure(saved_hmm25(S), S["ds"].subset(S["pre"]))
    log(f"  state structure: between-player share {structure['between_player_share']:.3f}")
    out.update(_frame(S))
    return out, {"names": S["ds"].names, "checks": checks, "structure": structure, "provenance": S["hq"].provenance(),
                 "cohort": {k: S[k] for k in ("warm", "warm_pool", "hmm_players")}}


def part_swap25(processed: str) -> tuple[dict, dict]:
    """The $0.25/$0.50 1-6 July HMM (refitted exactly as in H6) on the $0.10/$0.25 players."""
    S = setup25(processed)
    hq = HandHQ(processed, "handhq50")
    tree, index = hq.tree()
    W = setup50(hq, tree, index, "W1", *WINDOWS["W1"])
    h = fit_hmm(W, W["seed"])
    ref = references()["W1"]
    checks = [check("$0.25/$0.50 1-6 July hybrid refitted, test", ref["switching"], hyb(W, tables(h))[W["test"]].mean())]
    mapped, exact = map_hmm(tree.keys, tables(h), S["tree"].keys)
    p_pop = renormalise(mapped["theta_pop"][S["ds"].leaf], S["ds"].legal_matrix())
    out = {"switching": hyb(S, mapped, p_pop=p_pop), "fixed": hyb(S, mapped, fixed=True, p_pop=p_pop)}
    log(f"  $0.25/$0.50 HMM on $0.10/$0.25 players: switching {out['switching'][S['test']].mean():.5f}, fixed "
        f"{out['fixed'][S['test']].mean():.5f}, static {S['ll_static'][S['test']].mean():.5f}; cells matched exactly "
        f"{exact:.1%}")
    return out, {"checks": checks, "mapped_exact": exact, "static_test_mean": float(S["ll_static"][S["test"]].mean())}


def part_thin25(processed: str) -> tuple[dict, dict]:
    """$0.10/$0.25 with each player's hands thinned at random (whole hands), scored with the main study's HMM."""
    S = setup25(processed)
    hmm = _load_hmm(S["tree"])
    out, info = {}, []
    for q, draw in THIN:
        keep = thin_mask(S["ds"], q, THIN_SEED + draw)
        sub = S["ds"].subset(keep)
        T = _setting(S["hq"], S["tree"], sub, S["theta_pop"], S["phi_pop"], S["val"][keep], S["test"][keep],
                     S["pre"][keep], name=f"thin {q:g}")
        tag = f"q{q:g}_d{draw}"
        out[f"{tag}_keep"] = keep
        out[f"{tag}_static"] = T["ll_static"]
        out[f"{tag}_switching"] = hyb(T, hmm)
        out[f"{tag}_fixed"] = hyb(T, hmm, fixed=True)
        info.append({"q": q, "draw": draw, "decisions": int(keep.sum()), "test_decisions": int(T["test"].sum())})
        log(f"  kept {q:.0%} (draw {draw}): {int(keep.sum()):,} decisions; static {T['ll_static'][T['test']].mean():.5f} "
            f"fixed {out[f'{tag}_fixed'][T['test']].mean():.5f} switching {out[f'{tag}_switching'][T['test']].mean():.5f}")
    return out, {"thinned": info}


def part_seeds25(processed: str) -> tuple[dict, dict]:
    """The $0.10/$0.25 HMM refitted: once with the main study's seed (must give the saved model), then two others."""
    S = setup25(processed, with_hmm_ds=True)
    saved = json.loads((RESULTS / "RQ2-REAL" / "hmm_model.json").read_text(encoding="utf-8"))
    h0 = fit_hmm(S, SEED25)
    refit = {"max_abs_theta_diff": float(np.abs(h0.theta - np.asarray(saved["theta"])).max()),
             "max_abs_A_diff": float(np.abs(h0.A - np.asarray(saved["A"])).max()),
             "max_abs_pi_diff": float(np.abs(h0.pi - np.asarray(saved["pi"])).max()),
             "loglik_per_decision": h0.fit_info["loglik_per_decision"],
             "saved_loglik_per_decision": saved["fit"]["loglik_per_decision"]}
    refit["ok"] = bool(refit["max_abs_theta_diff"] < 1e-5 and refit["max_abs_A_diff"] < 1e-8)
    log(f"  refit with the main study's seed vs saved model: {refit}")
    out, fits = {}, []
    for off in SEED_OFFSETS:
        h = fit_hmm(S, SEED25 + off)
        out[f"s{off}_switching"] = hyb(S, tables(h))
        out[f"s{off}_fixed"] = hyb(S, tables(h), fixed=True)
        fits.append({"seed": SEED25 + off, "loglik_per_decision": h.fit_info["loglik_per_decision"],
                     "iterations": h.fit_info["iterations"], "expected_duration": h.expected_duration().tolist()})
        log(f"  seed +{off}: switching {out[f's{off}_switching'][S['test']].mean():.5f} fixed "
            f"{out[f's{off}_fixed'][S['test']].mean():.5f}")
    return out, {"refit_check": refit, "fits": fits}


def part_types25(processed: str) -> tuple[dict, dict]:
    """States fitted as fixed types: the main study's K = 6 mixture, refitted, as the hybrid's states (A = I)."""
    S = setup25(processed, with_hmm_ds=True)
    h = fit_hmm(S, SEED25, switching=False)
    alone = decision_logloss(h.filter(S["ds"])["pred"], S["ds"].action)[S["test"]].mean()
    checks = [check("$0.10/$0.25 mixture K=6 alone, test", references()["25"]["mixture"], alone, hard=False)]
    out = {f"types_{rho:g}": hyb(S, tables(h), fixed=True, rho=rho) for rho in RHOS}
    for rho in RHOS:
        log(f"  types, rho {rho:g}: val {out[f'types_{rho:g}'][S['val']].mean():.5f} "
            f"test {out[f'types_{rho:g}'][S['test']].mean():.5f}")
    return out, {"checks": checks, "loglik_per_decision": h.fit_info["loglik_per_decision"]}


def part_stake50(processed: str) -> tuple[dict, dict]:
    """Every $0.25/$0.50 computation: three windows, own HMMs (all rhos), the $0.10/$0.25 HMM, other seeds, types."""
    hq = HandHQ(processed, "handhq50")
    tree, index = hq.tree()
    refs = references()
    hmm25 = _transfer_tables(tree, "")
    out, meta = {}, {"windows": {}, "provenance": hq.provenance(), "hmm25_mapped_exact": hmm25["mapped_exact"]}
    for name, (t0, days, seed) in WINDOWS.items():
        S = setup50(hq, tree, index, name, t0, days, seed)
        h = fit_hmm(S, seed)
        A = {"static": S["ll_static"]}
        for rho in RHOS:
            A[f"switching_{rho:g}"] = hyb(S, tables(h), rho=rho)
            A[f"fixed_{rho:g}"] = hyb(S, tables(h), fixed=True, rho=rho)
        checks = [check(f"$0.25/$0.50 {name} hybrid, test", refs[name]["switching"], A["switching_0.5"][S["test"]].mean()),
                  check(f"$0.25/$0.50 {name} fixed type, test", refs[name]["fixed"], A["fixed_0.5"][S["test"]].mean())]
        p25 = renormalise(hmm25["theta_pop"][S["ds"].leaf], S["ds"].legal_matrix())
        A["hmm25_switching"] = hyb(S, hmm25, p_pop=p25)
        A["hmm25_fixed"] = hyb(S, hmm25, fixed=True, p_pop=p25)
        if name == "W1":
            checks.append(check("$0.25/$0.50 W1 with the $0.10/$0.25 HMM (H6 transfer), test", refs["W1"]["transfer"],
                                A["hmm25_switching"][S["test"]].mean()))
        fits = []
        for off in SEED_OFFSETS:
            hs = fit_hmm(S, seed + off)
            A[f"s{off}_switching"] = hyb(S, tables(hs))
            A[f"s{off}_fixed"] = hyb(S, tables(hs), fixed=True)
            fits.append({"seed": seed + off, "loglik_per_decision": hs.fit_info["loglik_per_decision"],
                         "expected_duration": hs.expected_duration().tolist()})
        hm = fit_hmm(S, seed, switching=False)
        for rho in RHOS:
            A[f"types_{rho:g}"] = hyb(S, tables(hm), fixed=True, rho=rho)
        structure = state_structure(h, S["ds"].subset(S["pre"]))
        log(f"  {name}: test static {A['static'][S['test']].mean():.5f}, hybrid {A['switching_0.5'][S['test']].mean():.5f}, "
            f"fixed {A['fixed_0.5'][S['test']].mean():.5f}, with the $0.10/$0.25 HMM {A['hmm25_switching'][S['test']].mean():.5f} "
            f"/ {A['hmm25_fixed'][S['test']].mean():.5f}, types {A['types_0.5'][S['test']].mean():.5f}; between-player "
            f"share {structure['between_player_share']:.3f}")
        A.update(_frame(S))
        out.update({f"{name}_{k}": v for k, v in A.items()})
        meta["windows"][name] = {"names": S["ds"].names, "checks": checks, "structure": structure, "fits": fits,
                                 "first_day": t0 // DAY + 1, "days": list(days),
                                 "cohort": {k: S[k] for k in ("warm", "warm_pool", "hmm_players")},
                                 "hmm_loglik_per_decision": h.fit_info["loglik_per_decision"]}
    return out, meta


PART_FUNCS = {"base25": part_base25, "swap25": part_swap25, "thin25": part_thin25, "seeds25": part_seeds25,
              "types25": part_types25, "stake50": part_stake50}


def _cached(part: str) -> bool:
    p = CACHE / f"{part}.json"
    if not (p.exists() and (CACHE / f"{part}.npz").exists()):
        return False
    m = json.loads(p.read_text(encoding="utf-8"))
    return m.get("git_commit") == _git_commit() and m.get("git_dirty") is False


def compute(part: str, processed: str = "data/processed", fresh: bool = False) -> None:
    if not fresh and _cached(part):
        log(f"{part}: cached for this commit, skipped")
        return
    t = time.time()
    log(f"{part}: start")
    arrays, meta = PART_FUNCS[part](processed)
    meta.update(part=part, seconds=round(time.time() - t, 1), git_commit=_git_commit(), git_dirty=_git_dirty())
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f"{part}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, CACHE / f"{part}.npz")
    (CACHE / f"{part}.json").write_text(json.dumps(to_builtin(meta), indent=1), encoding="utf-8")
    log(f"{part}: done in {time.time() - t:.0f}s")


def _load(part: str) -> tuple[dict, dict]:
    meta = json.loads((CACHE / f"{part}.json").read_text(encoding="utf-8"))
    with np.load(CACHE / f"{part}.npz") as z:
        return {k: z[k] for k in z.files}, meta


# ------------------------------------------------------------------------------------------------- the record
def _pct(r: dict) -> str:
    return f"{r['share_fixed']:.0%} [{r['share_ci95'][0]:.0%}, {r['share_ci95'][1]:.0%}]"


def summarise() -> dict:
    loaded = {p: _load(p) for p in PARTS}
    (B, Bm), (SW, SWm), (TH, THm), (SE, SEm), (TY, TYm), (F, Fm) = (loaded[p] for p in PARTS)
    stamps = {p: {"git_commit": m["git_commit"], "git_dirty": m["git_dirty"], "seconds": m["seconds"]}
              for p, (_, m) in loaded.items()}
    mixed = len({s["git_commit"] for s in stamps.values()}) > 1 or any(s["git_dirty"] for s in stamps.values())
    if mixed:
        log(f"WARNING: the parts did not all run on one clean commit: {stamps}")

    names25 = np.asarray(Bm["names"], dtype=object)
    t25 = B["test"]
    cl25 = names25[B["player"]][t25]
    s25 = B["static"][t25]
    wins = Fm["windows"]

    def wt(n, key, sel="test"):
        return F[f"{n}_{key}"][F[f"{n}_{sel}"]]

    def wcl(n):
        return np.asarray(wins[n]["names"], dtype=object)[F[f"{n}_player"]][F[f"{n}_test"]]

    def w1(key, sel="test"):
        return wt("W1", key, sel)

    def w23(key, sel="test"):
        return np.concatenate([wt("W2", key, sel), wt("W3", key, sel)])

    cl1, cl23 = wcl("W1"), np.concatenate([wcl("W2"), wcl("W3")])
    rows = []

    def add(group, players, hmm, detail, static, fixed, switching, cl, seed):
        r = {"group": group, "players_from": players, "hmm_from": hmm, "detail": detail,
             **compare(static, fixed, switching, cl, seed)}
        rows.append(r)
        log(f"{group} | {players} | HMM {hmm} | {detail}: hybrid {r['hybrid_minus_static']:+.5f}, pooling "
            f"{r['fixed_minus_static']:+.5f}, switching {r['switching_minus_fixed']:+.5f}, fixed share {_pct(r)}")
        return r

    own = {"25": add("as tested", P25, H25, "rho 0.5", s25, B["fixed_0.5"][t25], B["switching_0.5"][t25], cl25, SEED25),
           "W1": add("as tested", P1, H1, "rho 0.5", w1("static"), w1("fixed_0.5"), w1("switching_0.5"), cl1, H6_SEED),
           "W23": add("as tested", P23, HOWN, "rho 0.5", w23("static"), w23("fixed_0.5"), w23("switching_0.5"), cl23,
                      SEED50)}
    swap = {"25": add("HMMs swapped", P25, H1, "situations matched by path", s25, SW["fixed"][t25],
                      SW["switching"][t25], cl25, SEED25),
            "W1": add("HMMs swapped", P1, H25, "situations matched by path", w1("static"), w1("hmm25_fixed"),
                      w1("hmm25_switching"), cl1, H6_SEED),
            "W23": add("HMMs swapped", P23, H25, "situations matched by path", w23("static"), w23("hmm25_fixed"),
                       w23("hmm25_switching"), cl23, SEED50)}

    best = lambda vals: min(vals, key=vals.get)
    eh_rho = json.loads((RESULTS / "EXP-HYBRID" / "result.json").read_text(encoding="utf-8"))["metrics"]["best_rho"]
    assert eh_rho == RHO, "the $0.10/$0.25 hybrid's validation choice of rho is no longer 0.5"
    rho_rows = {}
    r25 = best({r: B[f"fixed_{r:g}"][B["val"]].mean() for r in RHOS})
    rho_rows["25"] = add("rho chosen on validation", P25, H25, f"fixed type rho {r25:g}, hybrid rho 0.5", s25,
                         B[f"fixed_{r25:g}"][t25], B["switching_0.5"][t25], cl25, SEED25)
    for key, label, hmm, get, cl, seed in (("W1", P1, H1, w1, cl1, H6_SEED), ("W23", P23, HOWN, w23, cl23, SEED50)):
        rf = best({r: get(f"fixed_{r:g}", "val").mean() for r in RHOS})
        rs = best({r: get(f"switching_{r:g}", "val").mean() for r in RHOS})
        rho_rows[key] = add("rho chosen on validation", label, hmm, f"fixed type rho {rf:g}, hybrid rho {rs:g}",
                            get("static"), get(f"fixed_{rf:g}"), get(f"switching_{rs:g}"), cl, seed)

    seed_rows = {"25": [], "W1": [], "W23": []}
    for off in SEED_OFFSETS:
        seed_rows["25"].append(add("other EM seeds", P25, H25, f"refitted, seed +{off}", s25, SE[f"s{off}_fixed"][t25],
                                   SE[f"s{off}_switching"][t25], cl25, SEED25))
        seed_rows["W1"].append(add("other EM seeds", P1, H1, f"refitted, seed +{off}", w1("static"),
                                   w1(f"s{off}_fixed"), w1(f"s{off}_switching"), cl1, H6_SEED))
        seed_rows["W23"].append(add("other EM seeds", P23, HOWN, f"refitted, seed +{off}", w23("static"),
                                    w23(f"s{off}_fixed"), w23(f"s{off}_switching"), cl23, SEED50))

    type_rows = {}
    rt = best({r: TY[f"types_{r:g}"][B["val"]].mean() for r in RHOS})
    for r in sorted({RHO, rt}):
        type_rows[f"25_{r:g}"] = add("states fitted as fixed types", P25, "K = 6 mixture, same training set",
                                     f"rho {r:g}" + (" (validation choice)" if r == rt else ""), s25,
                                     TY[f"types_{r:g}"][t25], B["switching_0.5"][t25], cl25, SEED25)
    for key, label, get, cl, seed in (("W1", P1, w1, cl1, H6_SEED), ("W23", P23, w23, cl23, SEED50)):
        rt_ = best({r: get(f"types_{r:g}", "val").mean() for r in RHOS})
        for r in sorted({RHO, rt_}):
            type_rows[f"{key}_{r:g}"] = add("states fitted as fixed types", label, "K = 6 mixture, same training set",
                                            f"rho {r:g}" + (" (validation choice)" if r == rt_ else ""), get("static"),
                                            get(f"types_{r:g}"), get("switching_0.5"), cl, seed)

    thin_rows = {}
    for q, d in THIN:
        tag = f"q{q:g}_d{d}"
        keep = TH[f"{tag}_keep"]
        tt = B["test"][keep]
        thin_rows[tag] = add("thinned histories", P25, H25, f"{q:.0%} of each player's hands kept, draw {d + 1}",
                             TH[f"{tag}_static"][tt], TH[f"{tag}_fixed"][tt], TH[f"{tag}_switching"][tt],
                             names25[B["player"][keep]][tt], SEED25)

    # differences between stakes (independent resamples of each stake's players)
    def stake_diff(label, a, b):
        out = {"comparison": label}
        for stat, f in (("share_fixed", lambda s, fx, sw: (s - fx, s - sw)),
                        ("fixed_minus_static", lambda s, fx, sw: (fx - s, np.ones_like(s))),
                        ("switching_minus_fixed", lambda s, fx, sw: (sw - fx, np.ones_like(s)))):
            (na, da), (nb, db) = f(*a[:3]), f(*b[:3])
            ra, rb = draws(na, da, a[3], N_BOOT, a[4]), draws(nb, db, b[3], N_BOOT, b[4])
            ok = np.isfinite(ra) & np.isfinite(rb)
            out[stat] = float(na.sum() / da.sum() - nb.sum() / db.sum())
            out[f"{stat}_ci95"] = [float(np.quantile(ra[ok] - rb[ok], 0.025)), float(np.quantile(ra[ok] - rb[ok], 0.975))]
        log(f"stake difference {label}: share {out['share_fixed']:+.3f} {out['share_fixed_ci95']}, pooling "
            f"{out['fixed_minus_static']:+.5f} {out['fixed_minus_static_ci95']}, switching {out['switching_minus_fixed']:+.5f} "
            f"{out['switching_minus_fixed_ci95']}")
        return out

    A25 = (s25, B["fixed_0.5"][t25], B["switching_0.5"][t25], cl25, SEED25)
    A1 = (w1("static"), w1("fixed_0.5"), w1("switching_0.5"), cl1, H6_SEED)
    A23 = (w23("static"), w23("fixed_0.5"), w23("switching_0.5"), cl23, SEED50)
    diffs = [stake_diff("$0.10/$0.25 minus $0.25/$0.50 7-18 July", A25, A23),
             stake_diff("$0.10/$0.25 minus $0.25/$0.50 1-6 July", A25, A1)]

    # players split into thirds by decisions before the test days
    history, per_player = [], []

    def thirds(label, unit_pre, unit_test, static, fixed, switching, cl, seed):
        e = np.quantile(unit_pre, [1 / 3, 2 / 3])
        grp = np.digitize(unit_pre, e, right=True)
        for g in range(3):
            m = grp[unit_test] == g
            r = {"stake": label, "third": g + 1, "players": int((grp == g).sum()),
                 "pre_test_decisions_min": int(unit_pre[grp == g].min()),
                 "pre_test_decisions_median": float(np.median(unit_pre[grp == g])),
                 "pre_test_decisions_max": int(unit_pre[grp == g].max()),
                 **compare(static[m], fixed[m], switching[m], cl[m], seed)}
            history.append(r)
            log(f"history {label}, third {g + 1} (median {r['pre_test_decisions_median']:.0f} decisions before the test "
                f"days): pooling {r['fixed_minus_static']:+.5f}, switching {r['switching_minus_fixed']:+.5f}, share {_pct(r)}")

    pre25 = np.bincount(B["player"][B["pre"]], minlength=len(names25))
    thirds(P25, pre25, B["player"][t25], *A25)
    units_pre, units_test, off_ = [], [], 0
    for n in ("W2", "W3"):
        k = len(wins[n]["names"])
        units_pre.append(np.bincount(F[f"{n}_player"][F[f"{n}_pre"]], minlength=k))
        units_test.append(F[f"{n}_player"][F[f"{n}_test"]] + off_)
        off_ += k
    thirds(P23, np.concatenate(units_pre), np.concatenate(units_test), *A23)

    def players(label, window, names, player, test, pre, static, fixed, switching):
        k = len(names)
        nt = np.bincount(player[test], minlength=k)
        npre = np.bincount(player[pre], minlength=k)
        g_pool = np.bincount(player[test], weights=(static - fixed)[test], minlength=k)
        g_sw = np.bincount(player[test], weights=(fixed - switching)[test], minlength=k)
        for i in np.flatnonzero(nt):
            per_player.append({"stake": label, "window": window, "player": str(names[i]),
                               "pre_test_decisions": int(npre[i]), "test_decisions": int(nt[i]),
                               "pooling_gain": float(g_pool[i] / nt[i]), "switching_gain": float(g_sw[i] / nt[i]),
                               "hybrid_gain": float((g_pool[i] + g_sw[i]) / nt[i])})

    players("$0.10/$0.25", "1-6 July", names25, B["player"], t25, B["pre"], B["static"], B["fixed_0.5"],
            B["switching_0.5"])
    for n, lab in (("W1", "1-6 July"), ("W2", "7-12 July"), ("W3", "13-18 July")):
        players("$0.25/$0.50", lab, wins[n]["names"], F[f"{n}_player"], F[f"{n}_test"], F[f"{n}_pre"], F[f"{n}_static"],
                F[f"{n}_fixed_0.5"], F[f"{n}_switching_0.5"])

    states, structure = [], []
    for label, st in ((H25, Bm["structure"]), *((f"$0.25/$0.50 {n}", wins[n]["structure"]) for n in WINDOWS)):
        for k, (dur, share) in enumerate(zip(st["expected_duration"], st["stationary"])):
            states.append({"hmm": label, "state": k, "expected_duration_hands": dur, "stationary_share": share})
        structure.append({"hmm": label, "players": st["players"], "hands": st["hands"],
                          "between_player_share": st["between_player_share"], "modal_state_share": st["modal_state_share"],
                          "median_expected_duration_hands": float(np.median(st["expected_duration"]))})

    checks = [*Bm["checks"], *SWm["checks"], *TYm["checks"],
              *(c for n in WINDOWS for c in wins[n]["checks"]),
              {"check": "$0.10/$0.25 HMM refitted with the main study's seed equals the saved model",
               "recorded": 0.0, "now": SEm["refit_check"]["max_abs_theta_diff"],
               "abs_diff": SEm["refit_check"]["max_abs_theta_diff"], "tolerance": 1e-5, "ok": SEm["refit_check"]["ok"]},
              {"check": "static losses identical across parts", "recorded": float(s25.mean()),
               "now": SWm["static_test_mean"], "abs_diff": abs(float(s25.mean()) - SWm["static_test_mean"]),
               "tolerance": 1e-12, "ok": abs(float(s25.mean()) - SWm["static_test_mean"]) <= 1e-12}]
    n_bad = sum(not c["ok"] for c in checks)

    def mean_share(rs):
        return float(np.mean([r["share_fixed"] for r in rs]))

    o25, o1, o23 = own["25"], own["W1"], own["W23"]
    thin40 = [thin_rows["q0.4_d0"], thin_rows["q0.4_d1"]]
    thin20 = [thin_rows["q0.2_d0"], thin_rows["q0.2_d1"]]
    metrics = {
        "share_fixed_25": o25["share_fixed"], "share_fixed_25_ci_lo": o25["share_ci95"][0],
        "share_fixed_25_ci_hi": o25["share_ci95"][1],
        "share_fixed_w1": o1["share_fixed"], "share_fixed_w1_ci_lo": o1["share_ci95"][0],
        "share_fixed_w1_ci_hi": o1["share_ci95"][1],
        "share_fixed_w23": o23["share_fixed"], "share_fixed_w23_ci_lo": o23["share_ci95"][0],
        "share_fixed_w23_ci_hi": o23["share_ci95"][1],
        **{f"{p}_{k.lower()}": own[k][f] for k in ("25", "W1", "W23") for p, f in
           (("hybrid_minus_static", "hybrid_minus_static"), ("pooling", "fixed_minus_static"),
            ("switching", "switching_minus_fixed"))},
        "share_diff_25_minus_w23": diffs[0]["share_fixed"], "share_diff_25_minus_w23_ci_lo": diffs[0]["share_fixed_ci95"][0],
        "share_diff_25_minus_w23_ci_hi": diffs[0]["share_fixed_ci95"][1],
        "pooling_diff_25_minus_w23": diffs[0]["fixed_minus_static"],
        "pooling_diff_25_minus_w23_ci_lo": diffs[0]["fixed_minus_static_ci95"][0],
        "pooling_diff_25_minus_w23_ci_hi": diffs[0]["fixed_minus_static_ci95"][1],
        "switching_diff_25_minus_w23": diffs[0]["switching_minus_fixed"],
        "switching_diff_25_minus_w23_ci_lo": diffs[0]["switching_minus_fixed_ci95"][0],
        "switching_diff_25_minus_w23_ci_hi": diffs[0]["switching_minus_fixed_ci95"][1],
        "share_diff_25_minus_w1": diffs[1]["share_fixed"], "share_diff_25_minus_w1_ci_lo": diffs[1]["share_fixed_ci95"][0],
        "share_diff_25_minus_w1_ci_hi": diffs[1]["share_fixed_ci95"][1],
        "swap_share_25_players_w1_hmm": swap["25"]["share_fixed"], "swap_share_w1_players_25_hmm": swap["W1"]["share_fixed"],
        "swap_share_w23_players_25_hmm": swap["W23"]["share_fixed"],
        "swap_hybrid_25_players_w1_hmm": swap["25"]["hybrid_minus_static"],
        "swap_pooling_25_players_w1_hmm": swap["25"]["fixed_minus_static"],
        "rho_fixed_chosen_25": r25,
        "thin40_share_mean": mean_share(thin40), "thin20_share_mean": mean_share(thin20),
        "thin40_pooling_mean": float(np.mean([r["fixed_minus_static"] for r in thin40])),
        "thin20_pooling_mean": float(np.mean([r["fixed_minus_static"] for r in thin20])),
        "seed_share_25_min": min(r["share_fixed"] for r in [o25, *seed_rows["25"]]),
        "seed_share_25_max": max(r["share_fixed"] for r in [o25, *seed_rows["25"]]),
        "seed_share_w23_min": min(r["share_fixed"] for r in [o23, *seed_rows["W23"]]),
        "seed_share_w23_max": max(r["share_fixed"] for r in [o23, *seed_rows["W23"]]),
        "rho_share_25": rho_rows["25"]["share_fixed"], "rho_share_w23": rho_rows["W23"]["share_fixed"],
        "types_share_25": type_rows["25_0.5"]["share_fixed"], "types_share_w1": type_rows["W1_0.5"]["share_fixed"],
        "types_share_w23": type_rows["W23_0.5"]["share_fixed"],
        **{f"history_25_third{r['third']}_share": r["share_fixed"] for r in history if r["stake"] == P25},
        **{f"history_25_third{r['third']}_pooling": r["fixed_minus_static"] for r in history if r["stake"] == P25},
        **{f"history_w23_third{r['third']}_share": r["share_fixed"] for r in history if r["stake"] == P23},
        "between_player_share_25": Bm["structure"]["between_player_share"],
        **{f"between_player_share_{n.lower()}": wins[n]["structure"]["between_player_share"] for n in WINDOWS},
        "reproduction_checks_failed": n_bad,
    }
    rec = write_result(
        "EXP-FIXED-SHARE", "Exploratory: why one fixed state per player kept less of the hybrid's gain at $0.10/$0.25",
        "RQ2", "historical-oos", metrics,
        tables={"shares": rows, "stake_differences": diffs, "by_history": history, "per_player": per_player,
                "states": states, "state_structure": structure, "checks": checks},
        config={"pre_registered": False,
                "designed": "5 December 2026, after the H7-H9 result was known; all checks chosen before any was run",
                "settings": {P25: "EXP-HYBRID cohort (300 players), test 5-6 July, the main study's HMM (RQ2-REAL)",
                             P1: "H6 cohort (33 players), test 5-6 July, HMM refitted with the H6 seed",
                             P23: "H7-H9 cohorts (75 players, 7-12 and 13-18 July pooled), each window's HMM"},
                "rho": RHO, "rho_grid": list(RHOS), "thinning": [list(t) for t in THIN], "thinning_seed": THIN_SEED,
                "em_seed_offsets": list(SEED_OFFSETS),
                "bootstrap": f"{N_BOOT} player resamples with each setting's study seed ({SEED25}, {H6_SEED}, {SEED50})",
                "parts": stamps},
        seeds=[SEED25, H6_SEED, SEED50, THIN_SEED],
        data_provenance={"handhq_0.10_0.25": Bm["provenance"], "handhq_0.25_0.50": Fm["provenance"]}, oos=True,
        headline=(f"Exploratory: one fixed state per player kept {o25['share_fixed']:.0%} of the hybrid's gain at "
                  f"$0.10/$0.25 (CI {o25['share_ci95'][0]:.0%} to {o25['share_ci95'][1]:.0%}) against "
                  f"{o23['share_fixed']:.0%} at $0.25/$0.50 (7-18 July): its pooling part was {-o25['fixed_minus_static']:.4f} "
                  f"against {-o23['fixed_minus_static']:.4f} nats per decision, the switching part "
                  f"{-o25['switching_minus_fixed']:.4f} against {-o23['switching_minus_fixed']:.4f}. Keeping 40% of each "
                  f"$0.10/$0.25 player's hands gave {mean_share(thin40):.0%}; with rho chosen on validation for the fixed "
                  f"type it kept {rho_rows['25']['share_fixed']:.0%} at $0.10/$0.25 and {rho_rows['W23']['share_fixed']:.0%} "
                  f"at $0.25/$0.50."),
        verdict="exploratory",
        notes=("Designed and run after the H7-H9 result was known; nothing here is a confirmatory test."
               + (f" {n_bad} reproduction check(s) failed; see checks.csv." if n_bad else "")
               + (" The parts did not all run on one clean commit; see config.parts." if mixed else "")))
    log(f"wrote EXP-FIXED-SHARE ({len(rows)} share rows; {n_bad} failed checks)")
    return rec


def run(processed: str = "data/processed", fresh: bool = False) -> dict:
    for p in PARTS:
        compute(p, processed, fresh)
    return summarise()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", nargs="+", choices=PARTS, help="compute and cache these parts (no record)")
    ap.add_argument("--summarise", action="store_true", help="write the record from the cached parts")
    ap.add_argument("--fresh", action="store_true", help="recompute parts even when cached for this commit")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    if a.part:
        for p in a.part:
            compute(p, a.processed, a.fresh)
    elif a.summarise:
        summarise()
    else:
        run(a.processed, a.fresh)
