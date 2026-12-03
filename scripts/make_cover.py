"""Cover image: the filter reading a simulated opponent that switches between bluff-heavy and value-heavy play.

    python scripts/make_cover.py  ->  docs/cover.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mindreader.hmm.contextual import ContextualHMM
from mindreader.sim.archetypes import STATE_NAMES
from mindreader.sim.opponents import PROFILES
from mindreader.sim.sequences import HandLibrary, sample_opponents, true_tables

ROOT = Path(__file__).resolve().parents[1]
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LABELS = ["Tight", "Loose", "Aggressive", "Passive", "Bluff-heavy", "Value-heavy", "Exploitative", "Unpredictable"]


def main():
    lib = HandLibrary.load(ROOT / "data" / "synthetic" / "libraries.pkl")
    theta, phi = true_tables(lib)
    ds = sample_opponents(lib, [PROFILES["bluff_value_switcher"]], 500, seed=21)
    K = len(STATE_NAMES)
    h = ContextualHMM(K, lib.tree)
    h.theta, h.phi = theta, phi
    h.theta_pop = theta.mean(axis=0)
    h.phi_pop = phi.mean(axis=0)
    h.pi = np.full(K, 1 / K)
    stay = 1 - 1 / 150
    h.A = np.full((K, K), (1 - stay) / (K - 1))
    np.fill_diagonal(h.A, stay)
    out = h.filter(ds)
    post = out["post"]
    step_of = out["step_of"]
    truth = np.zeros(len(post), dtype=int)
    truth[step_of] = ds.state
    x = np.arange(1, len(post) + 1)
    fig = plt.figure(figsize=(12, 6.3), dpi=110)
    ax0 = fig.add_axes([0.06, 0.86, 0.9, 0.06])
    ax0.imshow(truth[None, :], aspect="auto", cmap=matplotlib.colors.ListedColormap(S), vmin=-0.5, vmax=7.5,
               extent=[0.5, len(post) + 0.5, 0, 1])
    ax0.set_axis_off()
    ax0.text(0, 1.35, "True hidden state of a simulated opponent, hand by hand", transform=ax0.transAxes, fontsize=13,
             color="#1a1a18", fontweight="bold")
    ax = fig.add_axes([0.06, 0.25, 0.9, 0.57])
    ax.stackplot(x, post.T, colors=S, linewidth=0)
    ax.set_xlim(1, len(post))
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(state | actions so far)", fontsize=12)
    ax.set_xlabel("hand", fontsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=S[i]) for i in range(K)]
    ax.legend(handles, LABELS, ncol=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=10.5,
              handlelength=1.2, columnspacing=1.2)
    out_path = ROOT / "docs" / "cover.png"
    fig.savefig(out_path, facecolor="white")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
