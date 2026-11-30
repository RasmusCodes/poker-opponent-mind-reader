"""Build resources/preflop_equity.json: all-in equity of each of the 169 starting-hand classes against one random
hand, by Monte Carlo with the package's own evaluator, and each class's percentile among the 1,326 holdings.

    python scripts/build_preflop_table.py --samples 40000 --seed 20261127
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mindreader.poker.cards import HAND_CLASSES, RANKS, SUITS, card
from mindreader.poker.evaluator import evaluate


def class_combos(cls: str) -> list[tuple[int, int]]:
    r1, r2 = cls[0], cls[1]
    out = []
    for s1 in SUITS:
        for s2 in SUITS:
            a, b = card(r1 + s1), card(r2 + s2)
            if a == b:
                continue
            if len(cls) == 2 and SUITS.index(s1) >= SUITS.index(s2):
                continue
            if len(cls) == 3 and cls[2] == "s" and s1 != s2:
                continue
            if len(cls) == 3 and cls[2] == "o" and s1 == s2:
                continue
            out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "src/mindreader/resources/preflop_equity.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    eq, se, ncombo = [], [], []
    for cls in HAND_CLASSES:
        combos = class_combos(cls)
        ncombo.append(len(combos))
        S = args.samples
        pick = rng.integers(0, len(combos), size=S)
        hero = np.array(combos)[pick]                                   # (S, 2)
        deck = np.tile(np.arange(52), (S, 1))
        mask = (deck != hero[:, :1]) & (deck != hero[:, 1:2])
        rest = deck[mask].reshape(S, 50)
        rest = rng.permuted(rest, axis=1)[:, :7]                         # 2 opponent cards + 5 board cards
        board = rest[:, 2:]
        v_h = evaluate(np.hstack([hero, board]))
        v_o = evaluate(np.hstack([rest[:, :2], board]))
        score = (v_h > v_o) + 0.5 * (v_h == v_o)
        eq.append(float(score.mean()))
        se.append(float(score.std(ddof=1) / np.sqrt(S)))
    eq = np.array(eq)
    ncombo = np.array(ncombo)
    order = np.argsort(eq, kind="stable")
    below = np.zeros(len(eq))
    cum = 0.0
    for i in order:
        below[i] = (cum + 0.5 * ncombo[i]) / ncombo.sum()
        cum += ncombo[i]
    out = {"description": "All-in equity of each starting-hand class vs one uniformly random hand (Monte Carlo), "
                          "and its mid-rank percentile among the 1,326 holdings.",
           "classes": HAND_CLASSES, "equity": [round(x, 5) for x in eq], "equity_se": [round(x, 5) for x in se],
           "combos": ncombo.tolist(), "percentile": [round(float(x), 5) for x in below],
           "samples_per_class": args.samples, "seed": args.seed}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    top = sorted(zip(eq, HAND_CLASSES), reverse=True)
    print("top:", top[:5], "bottom:", top[-3:], "max se:", max(se))


if __name__ == "__main__":
    main()
