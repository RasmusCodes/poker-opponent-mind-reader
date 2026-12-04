"""Exploratory follow-ups on HandHQ (NOT pre-registered; run after the pre-registered results were known).

EXP-HYBRID  Does a hidden state help *on top of* each player's own statistics? Player-adapted HMM: in state s the
            emission is the player's static prediction tilted by the state's deviation from the pool,
                E_d[s] ∝ p_static(d) · (θ[s, c_d] / θ_pop[c_d])^ρ,
            filtered online exactly like the HMM. ρ = 0 is the static model; ρ is chosen on validation.
EXP-TILT    Do players change after a big loss? Residual aggression (did they bet/raise minus the static model's
            predicted probability of doing so) in the hand after losing ≥ 20 bb, winning ≥ 20 bb, or neither.

    python -m mindreader.experiments.exploratory_real
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..bayes.hierarchical import smooth_tree
from ..datasets.handhq import PERIODS, HandHQ
from ..models.evaluation import cluster_bootstrap_diff, decision_logloss
from ..models.predictive import StaticModel, renormalise
from ..poker.context import AGGRESSIVE
from .real_handhq import SEED, log
from .registry import RESULTS, write_result


def _load_hmm(tree):
    d = json.loads((RESULTS / "RQ2-REAL" / "hmm_model.json").read_text(encoding="utf-8"))
    assert d["cells"] == tree.keys, "saved HMM was fitted on a different context tree"
    return {k: np.asarray(d[k]) for k in ("pi", "A", "theta", "theta_pop")}


def hybrid_filter(ds, p_static, p_pop, hmm, rho: float, within_hand: bool = True):
    """Online predictions of the hybrid. The state belief starts at pi for each player, is updated after every
    decision and moves through A between hands. within_hand=False freezes the belief during a hand, so a decision is
    predicted from earlier hands only (the hand's decisions still update the belief once the hand is over)."""
    theta, A, pi = hmm["theta"], hmm["A"], hmm["pi"]
    step_of, step_player, _, bounds = ds.steps()
    change = np.ones(len(ds), dtype=bool)
    change[1:] = step_of[1:] != step_of[:-1]
    db = np.append(np.flatnonzero(change), len(ds))
    pred = np.zeros_like(p_static)
    lm = ds.legal_matrix().astype(float)
    for i in range(len(bounds) - 1):
        belief = pi.copy()
        for s in range(bounds[i], bounds[i + 1]):
            post = belief
            for d in range(db[s], db[s + 1]):
                tilt = np.divide(theta[:, ds.leaf[d], :], p_pop[d][None, :], out=np.ones_like(theta[:, 0, :]),
                                 where=p_pop[d][None, :] > 0) ** rho
                E = p_static[d][None, :] * tilt * lm[d][None, :]
                E = E / E.sum(axis=1, keepdims=True)
                pred[d] = (post if within_hand else belief) @ E
                post = post * E[:, ds.action[d]]
                post = post / post.sum()
            belief = post @ A
    return pred


def hybrid_variants(hmm: dict) -> dict:
    """Where the hybrid's information comes from (added after the H6 replication result was known):

    switching          the fitted transition matrix, belief updated after every decision (the model as tested);
    fixed_type         A = I: one state per player for the whole history, i.e. a mixture over player types;
    within_hand_only   every hand restarts from pi: only earlier decisions of the same hand inform the state;
    across_hands_only  belief frozen during a hand: only the player's earlier hands inform the state.
    """
    K = len(hmm["pi"])
    return {"switching": (hmm, True),
            "fixed_type": ({**hmm, "A": np.eye(K)}, True),
            "within_hand_only": ({**hmm, "A": np.tile(hmm["pi"], (K, 1))}, True),
            "across_hands_only": (hmm, False)}


def decompose_hybrid(ds, mask, p_static, p_pop, hmm, rho, ll_static, seed) -> list[dict]:
    """Test log-loss of each hybrid variant and its difference from the static model (cluster bootstrap)."""
    rows = []
    for name, (h, within) in hybrid_variants(hmm).items():
        ll = decision_logloss(hybrid_filter(ds, p_static, p_pop, h, rho, within_hand=within), ds.action)
        c = cluster_bootstrap_diff(ll[mask], ll_static[mask], ds.player[mask], n_boot=2000, seed=seed)
        rows.append({"variant": name, "test_log_loss": float(ll[mask].mean()), **c})
        log(f"  {name}: test {rows[-1]['test_log_loss']:.5f}, minus static {c['mean_diff']:+.5f} "
            f"[{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]")
    return rows


def run(processed: str = "data/processed", parts=("hybrid", "tilt")) -> None:
    t0 = time.time()
    hq = HandHQ(processed)
    tree, index = hq.tree()
    rng = np.random.default_rng(SEED)
    hp = hq.hands_per_period()
    warm_pool = np.sort(hp[(hp.train >= 300) & (hp.test >= 300)].player.to_numpy())
    warm = rng.choice(warm_pool, size=min(300, len(warm_pool)), replace=False)   # same draw as the main study
    counts = hq.population_counts(tree, index, *PERIODS["train"])
    theta_pop = smooth_tree(counts, tree, kappa=8.0, root_kappa=1.0)
    ds, df = hq.decisions(warm, tree=tree, index=index)
    st = StaticModel(kappa=8.0)
    st.theta_pop = theta_pop
    p_static = st.predict_all(ds)
    p_pop = renormalise(theta_pop[ds.leaf], ds.legal_matrix())
    hmm = _load_hmm(tree)
    val = (ds.t >= PERIODS["validation"][0]) & (ds.t < PERIODS["validation"][1])
    test = ds.t >= PERIODS["test"][0]
    rows, preds = [], {}
    for rho in ((0.0, 0.25, 0.5, 1.0) if "hybrid" in parts else ()):
        p = hybrid_filter(ds, p_static, p_pop, hmm, rho)
        ll = decision_logloss(p, ds.action)
        rows.append({"rho": rho, "val_log_loss": float(ll[val].mean()), "test_log_loss": float(ll[test].mean())})
        preds[rho] = ll
        log(f"hybrid rho={rho}: val {rows[-1]['val_log_loss']:.5f} test {rows[-1]['test_log_loss']:.5f}")
    if "hybrid" in parts:
        best = min(rows, key=lambda r: r["val_log_loss"])["rho"]
        log("decomposition (added after the H6 replication result was known):")
        decomp = decompose_hybrid(ds, test, p_static, p_pop, hmm, best, decision_logloss(p_static, ds.action), SEED)
        _write_hybrid(hq, ds, rows, preds, test, decomp)
    if "tilt" in parts:
        _tilt(hq, ds, df, p_static, rng)
    log(f"exploratory done in {time.time() - t0:.0f}s")


def _write_hybrid(hq, ds, rows, preds, test, decomp) -> None:
    best = min(rows, key=lambda r: r["val_log_loss"])["rho"]
    comp = cluster_bootstrap_diff(preds[best][test], preds[0.0][test], ds.player[test], seed=SEED)
    write_result("EXP-HYBRID", "Exploratory: hidden states on top of each player's own statistics", "RQ2", "historical-oos",
                 {"best_rho": best, "hybrid_minus_static": comp["mean_diff"], "ci_lo": comp["ci95"][0],
                  "ci_hi": comp["ci95"][1], "p_value": comp["p_value"]},
                 tables={"rho_grid": rows, "decomposition": decomp}, seeds=[SEED], data_provenance=hq.provenance(),
                 oos=True,
                 config={"pre_registered": False, "hmm": "RQ2-REAL hmm_model.json (K=6, sticky 50)", "static": "kappa 8",
                         "decomposition": "variants of hybrid_variants(); added after the H6 replication result was known"},
                 headline=(f"Exploratory: letting the 6 hidden states tilt each player's own statistics (rho = {best} chosen on "
                           f"validation) changes test log-loss by {comp['mean_diff']:+.4f} nats per decision "
                           f"(95% CI {comp['ci95'][0]:+.4f} to {comp['ci95'][1]:+.4f})."),
                 verdict="exploratory")


def _tilt(hq, ds, df, p_static, rng) -> None:
    """Residual aggression after big results (see the module docstring)."""
    step_of, step_player, step_hand, bounds = ds.steps()
    net_step = np.zeros(len(step_player))
    net_step[step_of] = df["net"].to_numpy()
    prev_net = np.full(len(step_player), np.nan)
    same = np.zeros(len(step_player), dtype=bool)
    same[1:] = step_player[1:] == step_player[:-1]
    prev_net[1:] = np.where(same[1:], net_step[:-1], np.nan)
    pn = prev_net[step_of]
    lm = ds.legal_matrix()
    can_aggr = lm[:, list(AGGRESSIVE)].any(axis=1)
    p_aggr = p_static[:, list(AGGRESSIVE)].sum(axis=1)
    y = np.isin(ds.action, AGGRESSIVE).astype(float)
    resid = y - p_aggr
    groups = {"after_big_loss": pn <= -20, "after_big_win": pn >= 20, "neutral": np.abs(pn) < 5}
    trows = []
    for g, m in groups.items():
        m = m & can_aggr
        trows.append({"condition": g, "decisions": int(m.sum()), "mean_residual_aggression": float(resid[m].mean()),
                      "observed_aggression": float(y[m].mean()), "predicted_aggression": float(p_aggr[m].mean())})
    base = groups["neutral"] & can_aggr
    comps = {}
    for g in ("after_big_loss", "after_big_win"):
        m = groups[g] & can_aggr
        # compare residual means: concatenate with labels and use per-player cluster bootstrap of the difference
        a, b = resid[m], resid[base]
        pa, pb = ds.player[m], ds.player[base]
        boot = []
        players = np.unique(np.concatenate([pa, pb]))
        sa = {p: (a[pa == p].sum(), (pa == p).sum()) for p in players}
        sb = {p: (b[pb == p].sum(), (pb == p).sum()) for p in players}
        arr = np.array([[sa[p][0], sa[p][1], sb[p][0], sb[p][1]] for p in players])
        for _ in range(2000):
            pick = arr[rng.integers(0, len(arr), len(arr))]
            boot.append(pick[:, 0].sum() / max(pick[:, 1].sum(), 1) - pick[:, 2].sum() / max(pick[:, 3].sum(), 1))
        comps[g] = {"diff_vs_neutral": float(a.mean() - b.mean()), "ci95": [float(np.quantile(boot, 0.025)),
                                                                           float(np.quantile(boot, 0.975))]}
    d = comps["after_big_loss"]
    write_result("EXP-TILT", "Exploratory: do players play more aggressively after a big loss?", "RQ3", "historical",
                 {"loss_minus_neutral": d["diff_vs_neutral"], "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1],
                  "win_minus_neutral": comps["after_big_win"]["diff_vs_neutral"]},
                 tables={"residual_aggression": trows,
                         "comparisons": [{"comparison": k, **v} for k, v in comps.items()]},
                 seeds=[SEED], data_provenance=hq.provenance(),
                 config={"pre_registered": False, "big_result_bb": 20, "neutral_bb": 5,
                         "residual": "1[bet or raise] - static model's predicted probability of a bet or raise"},
                 headline=(f"Exploratory: relative to hands after a neutral result, players bet or raise "
                           f"{abs(100 * d['diff_vs_neutral']):.1f} percentage points {'less' if d['diff_vs_neutral'] < 0 else 'more'} "
                           f"often than their own statistics predict after losing at least 20 big blinds (95% CI "
                           f"{100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f}), and "
                           f"{abs(100 * comps['after_big_win']['diff_vs_neutral']):.1f} points "
                           f"{'less' if comps['after_big_win']['diff_vs_neutral'] < 0 else 'more'} after winning as much: "
                           f"no sign of loss-specific tilt towards aggression."
                           if d['diff_vs_neutral'] < 0 and comps['after_big_win']['diff_vs_neutral'] < 0 else
                           f"Exploratory: after losing at least 20 big blinds players bet or raise {100 * d['diff_vs_neutral']:+.1f} "
                           f"percentage points relative to neutral hands (95% CI {100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f})."),
                 verdict="exploratory")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--only", nargs="*", choices=["hybrid", "tilt"])
    a = ap.parse_args()
    run(a.processed, tuple(a.only) if a.only else ("hybrid", "tilt"))
