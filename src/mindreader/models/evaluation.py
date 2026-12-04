"""Scoring rules and uncertainty for decision-level predictions.

Log-loss (nats per decision): −log p(observed action). It is a strictly proper scoring rule: its expectation is
minimised only by the true distribution, which is why model comparisons here use it. The Brier score and top-1
accuracy are reported alongside. Differences between models are tested with a cluster bootstrap over players
(decisions of one player are dependent, players are treated as independent).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["decision_logloss", "summarise", "cluster_bootstrap_diff", "cluster_bootstrap_ratio", "cluster_robustness",
           "kl_to_truth", "calibration_table", "holm"]


def decision_logloss(pred: np.ndarray, action: np.ndarray) -> np.ndarray:
    p = pred[np.arange(len(action)), action]
    return -np.log(np.maximum(p, 1e-12))


def summarise(pred: np.ndarray, ds, mask=None) -> dict:
    mask = np.ones(len(ds), dtype=bool) if mask is None else np.asarray(mask)
    a = ds.action[mask]
    p = pred[mask]
    ll = decision_logloss(p, a)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(a)), a] = 1
    out = {"n": int(mask.sum()), "log_loss": float(ll.mean()), "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
           "accuracy": float((p.argmax(axis=1) == a).mean())}
    if ds.truth is not None:
        out["kl_to_truth"] = float(kl_to_truth(p, ds.truth[mask]).mean())
    return out


def kl_to_truth(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    t = np.asarray(truth, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(t > 0, t * (np.log(np.maximum(t, 1e-300)) - np.log(np.maximum(pred, 1e-12))), 0.0)
    return terms.sum(axis=1)


def cluster_bootstrap_diff(loss_a: np.ndarray, loss_b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
                           seed: int = 0) -> dict:
    """Mean of (loss_a − loss_b) per decision with a 95% cluster-bootstrap interval and a two-sided p-value.

    Resamples whole players with replacement; the statistic is the decision-weighted mean difference.
    p-value: 2 × min(share of bootstrap means ≤ 0, share ≥ 0) (percentile test of zero difference).
    """
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    uniq, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    n = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    picks = rng.integers(0, G, size=(n_boot, G))
    boot = s[picks].sum(axis=1) / n[picks].sum(axis=1)
    mean = float(s.sum() / n.sum())
    # a bootstrap p-value cannot resolve below 1 / n_boot: report that floor instead of 0
    p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1.0 / n_boot)
    return {"mean_diff": mean, "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_value": float(min(1.0, p)), "p_floor": 1.0 / n_boot, "players": int(G), "decisions": int(len(diff))}


def cluster_bootstrap_ratio(num: np.ndarray, den: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
                            seed: int = 0) -> dict:
    """Ratio of two decision-weighted means, sum(num) / sum(den), with a 95% cluster-bootstrap interval.

    Used for "what share of a model's gain does a restricted version keep": num and den are per-decision gains over a
    common reference (loss of the reference minus loss of each model). Resamples whole players exactly as
    cluster_bootstrap_diff does for the same clusters and seed, so the two give intervals from the same resamples.
    The ratio is only meaningful while the denominator stays positive: den_nonpositive_share reports how many
    resamples it did not.
    """
    uniq, inv = np.unique(clusters, return_inverse=True)
    sn = np.bincount(inv, weights=np.asarray(num, dtype=float))
    sd = np.bincount(inv, weights=np.asarray(den, dtype=float))
    rng = np.random.default_rng(seed)
    G = len(uniq)
    picks = rng.integers(0, G, size=(n_boot, G))
    bn, bd = sn[picks].sum(axis=1), sd[picks].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = bn / bd
    boot = boot[np.isfinite(boot)]
    total = sd.sum()
    return {"ratio": float(sn.sum() / total) if total != 0 else float("nan"),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if len(boot) else [float("nan")] * 2,
            "den_nonpositive_share": float((bd <= 0).mean()), "players": int(G), "decisions": int(len(inv))}


def cluster_robustness(loss_a: np.ndarray, loss_b: np.ndarray, clusters: np.ndarray) -> dict:
    """Is a pooled difference carried by a few players? Complements the cluster bootstrap when players are few.

    Per-player mean of (loss_a − loss_b); how many players favour a (mean < 0); an exact two-sided sign test of
    "a player is as likely to favour a as b" (players with a mean of exactly 0 are dropped); and the range of the
    decision-weighted mean difference when each player is left out in turn.
    """
    diff = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    n = np.bincount(inv).astype(float)
    per = s / n
    G = len(uniq)
    k = int((per < 0).sum())
    m = G - int((per == 0).sum())
    tail = min(k, m - k)
    p_sign = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(tail + 1)) / 2.0 ** m) if m else 1.0
    loo = (s.sum() - s) / (n.sum() - n) if G > 1 else np.array([np.nan])
    return {"players": int(G), "players_a_better": k, "sign_test_p": float(p_sign),
            "median_player_diff": float(np.median(per)), "unweighted_mean_player_diff": float(per.mean()),
            "leave_one_out_min": float(np.min(loo)), "leave_one_out_max": float(np.max(loo)),
            "per_player": [{"player": str(u), "decisions": int(c), "mean_diff": float(v)}
                           for u, c, v in zip(uniq, n, per)]}


def calibration_table(pred: np.ndarray, action: np.ndarray, bins: int = 10) -> list[dict]:
    """Reliability of predicted probabilities: every (decision, action) pair is binned by its predicted probability."""
    p = pred.ravel()
    y = (np.arange(pred.shape[1])[None, :] == action[:, None]).ravel().astype(float)
    keep = p > 0
    p, y = p[keep], y[keep]
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        sel = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1)
        if sel.sum():
            out.append({"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "n": int(sel.sum()), "mean_pred": float(p[sel].mean()),
                        "observed": float(y[sel].mean())})
    return out


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a family of tests."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
