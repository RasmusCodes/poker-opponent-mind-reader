"""Bluff and value shares in the Pluribus hands: full information vs what showdowns reveal.

In the Pluribus logs every hole card is known, so the true composition of each player's bets is observable: the share
of postflop bets and raises made with weak hands (bucket 0: made-hand percentile < 0.45, which includes draws) and
with strong hands (bucket 2: ≥ 0.80). A HUD at a real table only sees cards at showdown, and bets that win
uncontested are never shown. This study measures that selection bias on real hands: the showdown-only estimate
against the full-information truth, per player, and whether a Beta posterior built from showdown data covers the truth.

    python -m mindreader.experiments.pluribus
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..bayes.beta_binomial import Beta
from ..bayes.hierarchical import EmpiricalBayesBeta
from .registry import ROOT, write_result

SEED = 20261202


def load(processed: Path) -> pd.DataFrame:
    import duckdb
    g = str(Path(processed) / "pluribus" / "decisions-*.parquet").replace("\\", "/")
    return duckdb.connect().execute(f"SELECT * FROM read_parquet('{g}')").df()


def run(processed: str = "data/processed") -> dict:
    df = load(Path(processed))
    manifest = json.loads((Path(processed) / "pluribus" / "manifest.json").read_text(encoding="utf-8"))
    agg = df[((df.family == 3) & df.action.isin([3, 4])) | ((df.family == 4) & (df.action == 5))].copy()
    agg = agg[agg.bucket >= 0]
    rng = np.random.default_rng(SEED)
    rows, pooled = [], {}
    for player, g in agg.groupby("player"):
        sd = g[g.showdown]
        hands = g.hand_key.unique()
        boot = []
        for _ in range(500):
            pick = rng.choice(hands, size=len(hands), replace=True)
            gg = g.set_index("hand_key").loc[pick]
            boot.append((gg.bucket == 0).mean())
        k_sd, n_sd = int((sd.bucket == 0).sum()), int(len(sd))
        post = Beta(1 + k_sd, 1 + n_sd - k_sd)
        lo, hi = post.interval(0.9)
        true_b = float((g.bucket == 0).mean())
        rows.append({"player": player, "aggressive_actions": int(len(g)), "hands": int(len(hands)),
                     "true_bluff_share": true_b, "true_bluff_ci_lo": float(np.quantile(boot, 0.025)),
                     "true_bluff_ci_hi": float(np.quantile(boot, 0.975)),
                     "true_value_share": float((g.bucket == 2).mean()),
                     "shown_actions": n_sd, "showdown_bluff_share": k_sd / n_sd if n_sd else None,
                     "showdown_value_share": float((sd.bucket == 2).mean()) if n_sd else None,
                     "showdown_posterior_90_lo": lo, "showdown_posterior_90_hi": hi,
                     "showdown_interval_covers_truth": bool(lo <= true_b <= hi),
                     "share_of_bets_shown": n_sd / len(g)})
    tab = pd.DataFrame(rows).sort_values("aggressive_actions", ascending=False)
    # pooled by street: how much of each street's betting is ever shown, and the bias
    street_rows = []
    for st, g in agg.groupby("street"):
        sd = g[g.showdown]
        street_rows.append({"street": int(st), "aggressive_actions": int(len(g)), "shown": int(len(sd)),
                            "true_bluff_share": float((g.bucket == 0).mean()),
                            "showdown_bluff_share": float((sd.bucket == 0).mean()) if len(sd) else None,
                            "true_value_share": float((g.bucket == 2).mean()),
                            "showdown_value_share": float((sd.bucket == 2).mean()) if len(sd) else None})
    # empirical-Bayes shrinkage of bluff shares across players (full information)
    eb = EmpiricalBayesBeta("ml").fit((tab.true_bluff_share * tab.aggressive_actions).round().to_numpy(),
                                      tab.aggressive_actions.to_numpy())
    tab["eb_bluff_share"] = eb.posterior_means((tab.true_bluff_share * tab.aggressive_actions).round(), tab.aggressive_actions)
    bias = (tab.showdown_bluff_share - tab.true_bluff_share).dropna()
    cover = float(tab.showdown_interval_covers_truth.mean())
    plu = tab[tab.player == "Pluribus"]
    hum = agg[agg.player != "Pluribus"]
    rec = write_result(
        "PLU-SHOWDOWN", "What showdowns hide: bluff shares with full information (Pluribus hands)", "RQ1/RQ4",
        "historical",
        {"players": int(len(tab)), "aggressive_actions": int(len(agg)),
         "share_of_bets_shown": float(agg.showdown.mean()),
         "true_bluff_share_all": float((agg.bucket == 0).mean()),
         "showdown_bluff_share_all": float((agg[agg.showdown].bucket == 0).mean()),
         "mean_bias_per_player": float(bias.mean()), "showdown_interval_coverage": cover,
         "pluribus_true_bluff_share": float(plu.true_bluff_share.iloc[0]) if len(plu) else None,
         "humans_true_bluff_share": float((hum.bucket == 0).mean()), "eb_prior_strength": eb.prior.a + eb.prior.b},
        tables={"players": tab.to_dict("records"), "by_street": street_rows},
        config={"bluff": "postflop bet or raise with made-hand percentile < 0.45 (includes draws)",
                "value": "postflop bet or raise with percentile >= 0.80", "interval": "Beta(1,1) posterior, 90% equal-tailed",
                "bootstrap": "500 resamples of hands per player"},
        seeds=[SEED], data_provenance={"dataset": "phh-dataset/pluribus", "upstream": manifest["upstream"],
                                       "upstream_commit": manifest["upstream_commit"], "licence": manifest["licence"],
                                       "hands": manifest["stats"]["hands_kept"]},
        headline=(f"Only {agg.showdown.mean():.0%} of postflop bets and raises reach showdown; the bluff share among shown "
                  f"bets is {(agg[agg.showdown].bucket == 0).mean():.1%} against a true {(agg.bucket == 0).mean():.1%}, "
                  f"and a showdown-only 90% interval covers a player's true share {cover:.0%} of the time."))
    print(rec["headline"])
    return rec


if __name__ == "__main__":
    run()
