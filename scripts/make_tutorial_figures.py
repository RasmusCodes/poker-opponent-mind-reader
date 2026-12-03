"""Figures for tutorials/: intermediate calculations, not just final answers. Deterministic.

    python scripts/make_tutorial_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from mindreader.bayes import Beta, fit_polya, polya_loglik, sequential_posteriors
from mindreader.decision.river_game import decision_regret_curve, price
from mindreader.experiments.synthetic import forgetting_theory
from mindreader.hmm import CategoricalHMM, posteriors, viterbi
from mindreader.hmm.core import forward

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tutorials" / "figures"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#1a1a18", "#6b6963", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "figure.constrained_layout.use": True})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def fig_beta_update():
    prior, k, n = Beta(2, 6), 6, 10
    x = np.linspace(0.001, 0.999, 500)
    post = prior.update(k, n)
    lik = x ** k * (1 - x) ** (n - k)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(x, stats.beta(prior.a, prior.b).pdf(x), color=MUTED, ls=":", lw=2, label=f"prior Beta({prior.a:g},{prior.b:g})")
    ax[0].plot(x, lik / lik.max() * stats.beta(post.a, post.b).pdf(x).max(), color=S[1], ls="--", lw=1.6, label=f"likelihood p^{k}(1-p)^{n - k} (scaled)")
    ax[0].fill_between(x, stats.beta(post.a, post.b).pdf(x), color=S[0], alpha=0.2)
    ax[0].plot(x, stats.beta(post.a, post.b).pdf(x), color=S[0], lw=2, label=f"posterior Beta({post.a:g},{post.b:g})")
    lo, hi = post.interval(0.9)
    ax[0].axvspan(lo, hi, color=S[0], alpha=0.06)
    ax[0].set(title="Prior × likelihood → posterior (6 bluffs in 10)", xlabel="bluff share p", ylabel="density")
    ax[0].legend(frameon=False, fontsize=8)
    rng = np.random.default_rng(1)
    seq = rng.random(60) < 0.35
    sp = sequential_posteriors(seq.astype(float), Beta(1, 1))
    t = np.arange(len(sp["mean"]))
    ax[1].fill_between(t, sp["lower"], sp["upper"], color=S[0], alpha=0.2, label="90% credible interval")
    ax[1].plot(t, sp["mean"], color=S[0], lw=2, label="posterior mean")
    ax[1].axhline(0.35, color=S[7], ls="--", lw=1.2, label="true p = 0.35")
    ax[1].set(title="Sequential updating: one observation at a time", xlabel="observations", ylabel="estimate", ylim=(0, 1))
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "01_beta_update.png")


def fig_coverage():
    rng = np.random.default_rng(2)
    ns = [5, 10, 20, 50, 100, 200, 500]
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    for i, p in enumerate([0.05, 0.2, 0.5]):
        cov = []
        for n in ns:
            k = rng.binomial(n, p, size=600)
            ci = np.array([Beta(1 + x, 1 + n - x).interval(0.9) for x in k])
            cov.append(np.mean((ci[:, 0] <= p) & (p <= ci[:, 1])))
        ax.plot(ns, cov, marker="o", color=S[i], lw=2, label=f"p = {p}")
    ax.axhline(0.9, color=INK, ls=":", lw=1)
    ax.set(xscale="log", ylim=(0.7, 1.0), title="Frequentist coverage of the 90% Beta(1,1) interval", xlabel="opportunities n", ylabel="coverage")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "01_coverage.png")


def fig_dirichlet():
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (alpha, lab) in enumerate([((2, 2, 2), "prior Dirichlet(2,2,2)"), ((2 + 18, 2 + 7, 2 + 3), "after 18 folds, 7 calls, 3 raises")]):
        th = rng.dirichlet(alpha, size=1500)
        xs, ys = th[:, 1] + th[:, 2] / 2, th[:, 2] * np.sqrt(3) / 2
        ax[0].scatter(xs, ys, s=3, alpha=0.3, color=S[i], label=lab)
    ax[0].plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=MUTED, lw=1)
    for (x, y, t) in [(-0.04, -0.05, "fold"), (1.0, -0.05, "call"), (0.47, 0.9, "raise")]:
        ax[0].text(x, y, t, color=INK)
    ax[0].set(title="Dirichlet samples on the simplex", aspect="equal")
    ax[0].axis("off")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    # Minka fixed point convergence vs truth
    alpha = np.array([4.0, 1.5, 0.8])
    th = rng.dirichlet(alpha, size=1500)
    N = rng.integers(10, 60, size=1500)
    counts = np.array([rng.multinomial(n, t) for n, t in zip(N, th)])
    est, lls = np.array([1.0, 1.0, 1.0]), []
    path = [est.copy()]
    for it in range(40):
        est = fit_polya(counts, alpha0=est, max_iter=1)
        path.append(est.copy())
        lls.append(polya_loglik(counts, est))
    path = np.array(path)
    for j in range(3):
        ax[1].plot(path[:, j], color=S[j], lw=2, label=f"alpha_{j + 1} (true {alpha[j]})")
        ax[1].axhline(alpha[j], color=S[j], ls=":", lw=1)
    ax[1].set(title="Minka's fixed point converging to the truth", xlabel="iteration", ylabel="estimate")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "02_dirichlet.png")


def fig_hmm_matrices():
    pi = np.array([0.5, 0.5])
    A = np.array([[0.9, 0.1], [0.1, 0.9]])
    E = np.array([[0.7, 0.2, 0.1], [0.25, 0.45, 0.30]])
    obs = np.array([0, 0, 1, 0, 2, 1, 1, 2, 1, 0, 0, 0])
    B = E[:, obs].T
    gamma, xi, ll = posteriors(pi, A, np.log(B))
    alpha, c, _ = forward(pi, A, B)
    from mindreader.hmm.core import backward
    beta = backward(A, B, c)
    path, best, delta, psi = viterbi(np.log(pi), np.log(A), np.log(B), return_trellis=True)
    fig, ax = plt.subplots(4, 1, figsize=(9, 7.4), sharex=True)
    for a, (m, title) in zip(ax[:3], [(alpha, "forward  alpha_hat_t = P(s_t | o_1..o_t)"),
                                        (beta / beta.max(axis=1, keepdims=True), "backward beta_hat_t (scaled per t)"),
                                        (gamma, "smoothed gamma_t = P(s_t | o_1..o_T)")]):
        a.imshow(m.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        for t in range(len(obs)):
            for s in range(2):
                a.text(t, s, f"{m[t, s]:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
        a.set_yticks([0, 1], ["tight", "loose"])
        a.set_title(title, loc="left")
        a.grid(False)
    a = ax[3]
    for t in range(1, len(obs)):
        for j in range(2):
            i = psi[t, j]
            on = path[t] == j and path[t - 1] == i
            a.plot([t - 1, t], [i, j], color=S[0] if on else GRID, lw=2.5 if on else 1)
    for t in range(len(obs)):
        for s in range(2):
            a.scatter([t], [s], s=60, color=S[0] if path[t] == s else "white", edgecolor=INK, zorder=3)
            a.text(t, s + 0.18, f"{delta[t, s]:.1f}", ha="center", fontsize=7, color=MUTED)
    a.set_yticks([0, 1], ["tight", "loose"])
    a.set_ylim(-0.4, 1.5)
    a.set_title("Viterbi trellis: back-pointers psi_t(j), log delta_t(j) labels, best path in blue", loc="left")
    a.set_xticks(range(len(obs)), [["fold", "call", "raise"][o] for o in obs], rotation=0, fontsize=8)
    a.grid(False)
    fig.suptitle(f"A two-state HMM on 12 hands: log P(o) = {ll:.3f}", x=0.01, ha="left", fontsize=11, fontweight="bold")
    save(fig, "04_hmm_matrices.png")


def fig_scaling():
    rng = np.random.default_rng(4)
    pi, A = np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]])
    B = rng.uniform(0.05, 0.5, size=(2000, 2))
    raw = [pi * B[0]]
    for t in range(1, 2000):
        raw.append((raw[-1] @ A) * B[t])
    raw = np.array(raw)
    alpha, c, ll = forward(pi, A, B)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    with np.errstate(divide="ignore"):
        ax.plot(np.log10(np.maximum(raw.sum(axis=1), 1e-320)), color=S[7], lw=2, label="unscaled alpha_t sum (underflows to 0)")
    ax.plot(np.cumsum(np.log10(c)), color=S[0], lw=2, ls="--", label="scaled: sum of log c_t (exact log-likelihood)")
    ax.axhline(np.log10(np.finfo(float).tiny), color=MUTED, ls=":", lw=1, label="smallest normal double")
    ax.set(title="Why the forward pass must be scaled", xlabel="t", ylabel="log10 P(o_1..o_t)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "04_scaling.png")


def fig_em():
    true = CategoricalHMM(2, 3)
    true.pi, true.A, true.B = np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.08, 0.92]]), np.array([[0.7, 0.2, 0.1], [0.2, 0.4, 0.4]])
    rng = np.random.default_rng(5)
    seqs = [true.sample(300, rng)[0] for _ in range(4)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for r in range(5):
        m = CategoricalHMM(2, 3, seed=r).init_random()
        hist = [m.em_step(seqs) for _ in range(60)]
        ax[0].plot(hist, color=S[r], lw=1.8, label=f"start {r + 1}: final {hist[-1]:.1f}")
        if r == 0:
            best = m
    ax[0].set(title="Baum-Welch from 5 starts: monotone, local optima", xlabel="iteration", ylabel="log-likelihood")
    ax[0].legend(frameon=False, fontsize=7.5)
    Bm = best.B if best.B[0, 0] > best.B[1, 0] else best.B[::-1]
    w = 0.38
    for s in range(2):
        ax[1].bar(np.arange(3) + s * 4 - w / 2, true.B[s], width=w, color=MUTED, label="true" if s == 0 else None)
        ax[1].bar(np.arange(3) + s * 4 + w / 2, Bm[s], width=w, color=S[s], label=f"estimated, state {s}")
    ax[1].set_xticks(list(range(3)) + list(range(4, 7)), ["fold", "call", "raise"] * 2)
    ax[1].set(title="Recovered emission probabilities", ylabel="probability")
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "06_baum_welch.png")


def fig_forgetting():
    lams = np.linspace(0.5, 0.999, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for i, D in enumerate([20, 100, 500]):
        mse = forgetting_theory(0.2, 0.25 ** 2, D, lams)
        ax[0].plot(lams, mse, color=S[i], lw=2, label=f"regimes of {D} hands, best lambda {lams[np.argmin(mse)]:.3f}")
        ax[0].scatter([lams[np.argmin(mse)]], [mse.min()], color=S[i], zorder=3)
    ax[0].set(yscale="log", title="Theory: variance + staleness bias", xlabel="lambda", ylabel="MSE")
    ax[0].legend(frameon=False, fontsize=8)
    p = ROOT / "results" / "RQ3-SYN" / "best_lambda.csv"
    if p.exists():
        import csv
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        D = [float(r["duration"]) if r["duration"] else 5000 for r in rows]
        ax[1].plot(D, [float(r["best_forgetting_log_loss"]) for r in rows], marker="o", color=S[1], lw=2, label="best fixed forgetting")
        ax[1].plot(D, [float(r["no_forgetting_log_loss"]) for r in rows], marker="o", color=MUTED, lw=2, label="no forgetting")
        ax[1].plot(D, [float(r["hmm_log_loss"]) for r in rows], marker="o", color=S[0], lw=2, label="HMM (learned switching)")
        ax[1].plot(D, [float(r["oracle_state_log_loss"]) for r in rows], marker="o", color=S[2], lw=1.5, ls="--", label="state oracle (card-blind)")
        ax[1].set(xscale="log", title="Simulation (RQ3-SYN): log-loss by regime length", xlabel="mean regime length (hands; rightmost = never switches)", ylabel="test log-loss")
        ax[1].legend(frameon=False, fontsize=7.5)
    save(fig, "07_forgetting.png")


def fig_river():
    pot, bet = 10.0, 7.5
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    b = np.linspace(0, 1, 200)
    ax[0].plot(b, b * (pot + 2 * bet) - bet, color=S[0], lw=2, label="EV(call)")
    ax[0].axhline(0, color=MUTED, lw=1)
    ax[0].axvline(price(pot, bet), color=S[7], ls="--", lw=1.5, label=f"break-even alpha = {price(pot, bet):.3f}")
    ax[0].set(title="EV of calling a polarised bet (pot 10, bet 7.5)", xlabel="bluff share beta", ylabel="bb")
    ax[0].legend(frameon=False, fontsize=8)
    for i, tb in enumerate([0.2, 0.3, 0.5]):
        r = decision_regret_curve(tb, pot, bet, [0, 2, 5, 10, 20, 40, 80, 160], Beta(2, 5), reps=3000, seed=i)
        ax[1].plot(np.array(r["n"]) + 1, r["bayes_regret"], color=S[i], lw=2, label=f"Bayes, true beta {tb}")
        ax[1].plot(np.array(r["n"]) + 1, r["mle_regret"], color=S[i], lw=1.5, ls="--", label=f"raw frequency, true beta {tb}")
    ax[1].set(xscale="log", title="Expected loss: Bayes vs raw frequency", xlabel="showdowns observed n (+1)", ylabel="bb per decision")
    ax[1].legend(frameon=False, fontsize=7)
    save(fig, "09_river.png")


def main():
    fig_beta_update()
    fig_coverage()
    fig_dirichlet()
    fig_hmm_matrices()
    fig_scaling()
    fig_em()
    fig_forgetting()
    fig_river()


if __name__ == "__main__":
    main()
