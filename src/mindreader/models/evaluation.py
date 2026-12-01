"""Scoring rules and uncertainty for decision-level predictions.

Log-loss (nats per decision): −log p(observed action). It is a strictly proper scoring rule: its expectation is
minimised only by the true distribution, which is why model comparisons here use it. The Brier score and top-1
accuracy are reported alongside. Differences between models are tested with a cluster bootstrap over players
(decisions of one player are dependent, players are treated as independent).
"""
from __future__ import annotations

import numpy as np

__all__ = ["decision_logloss", "summarise", "cluster_bootstrap_diff", "kl_to_truth", "calibration_table",
           "holm"]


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
