"""Loading the processed HandHQ decisions with DuckDB: de-duplication, periods, cohorts, population counts.

Periods follow docs/PREREGISTRATION.md: train = 1-3 July, validation = 4 July, test = 5-6 July 2009 (ET).
``t`` in the decision tables is seconds since 2009-07-01 00:00 ET.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..bayes.hierarchical import ContextTree
from ..models.dataset import DecisionSet, build_tree
from ..poker.context import FAMILIES, FAMILY_LEGAL

__all__ = ["HandHQ", "DAY", "PERIODS"]

DAY = 86400
PERIODS = {"train": (0, 3 * DAY), "validation": (3 * DAY, 4 * DAY), "test": (4 * DAY, 6 * DAY)}
COLS = ["hand_key", "t", "player", "order", "street", "family", "action", "path", "legal", "bucket", "showdown",
        "to_call", "pot", "net", "stack"]


class HandHQ:
    def __init__(self, processed: str | Path = "data/processed", source: str = "handhq"):
        import duckdb
        self.dir = Path(processed) / source
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.con = duckdb.connect()
        glob = str(self.dir / "decisions-*.parquet").replace("\\", "/")
        # identical hands appear in two source files now and then: keep one copy of each decision
        self.con.execute(f"""CREATE VIEW d AS SELECT * FROM read_parquet('{glob}')
                             QUALIFY ROW_NUMBER() OVER (PARTITION BY hand_key, player, "order") = 1""")

    def provenance(self) -> dict:
        m = self.manifest
        return {"dataset": f"phh-dataset/{m['source']}", "upstream": m["upstream"],
                "upstream_commit": m["upstream_commit"], "licence": m["licence"], "filter": m["filter"],
                "hands_kept": m["stats"].get("hands_kept"), "built": m["built"]}

    def tree(self) -> tuple[ContextTree, dict]:
        paths = [r[0] for r in self.con.execute("SELECT DISTINCT path FROM d ORDER BY path").fetchall()]
        tree = ContextTree.empty(FAMILIES, FAMILY_LEGAL)
        index = {p: tree.add_path(p.split("|")) for p in paths}
        return tree, index

    def population_counts(self, tree: ContextTree, index: dict, t0: int, t1: int) -> np.ndarray:
        rows = self.con.execute(f"SELECT path, action, COUNT(*) FROM d WHERE t >= {t0} AND t < {t1} "
                                f"GROUP BY path, action").fetchall()
        counts = np.zeros((len(tree), 6))
        for path, action, n in rows:
            counts[index[path], int(action)] += n
        return counts

    def hands_per_period(self) -> pd.DataFrame:
        q = f"""WITH hh AS (SELECT DISTINCT player, hand_key, t FROM d)
                SELECT player,
                  SUM(CASE WHEN t < {PERIODS['train'][1]} THEN 1 ELSE 0 END) AS train,
                  SUM(CASE WHEN t >= {PERIODS['validation'][0]} AND t < {PERIODS['validation'][1]} THEN 1 ELSE 0 END) AS validation,
                  SUM(CASE WHEN t >= {PERIODS['test'][0]} THEN 1 ELSE 0 END) AS test
                FROM hh GROUP BY player"""
        return self.con.execute(q).df()

    def decisions(self, players, t0: int = 0, t1: int = 10 * DAY, tree: ContextTree | None = None,
                  index: dict | None = None) -> tuple[DecisionSet, pd.DataFrame]:
        players = list(players)
        self.con.execute("CREATE OR REPLACE TEMP TABLE sel(player VARCHAR)")
        self.con.executemany("INSERT INTO sel VALUES (?)", [(p,) for p in players])
        df = self.con.execute(f"""SELECT {', '.join('"order"' if c == 'order' else c for c in COLS)} FROM d
                                  WHERE player IN (SELECT player FROM sel) AND t >= {t0} AND t < {t1}""").df()
        df = df.sort_values(["player", "hand_key", "order"], kind="stable").reset_index(drop=True)
        if tree is None:
            tree, leaf = build_tree(df["path"].to_numpy())
        else:
            leaf = df["path"].map(index).to_numpy()
        names, pidx = np.unique(df["player"].to_numpy(), return_inverse=True)
        ds = DecisionSet(player=pidx.astype(np.int64), hand=df["hand_key"].to_numpy(np.int64), leaf=leaf.astype(np.int64),
                         action=df["action"].to_numpy(np.int64), family=df["family"].to_numpy(np.int64),
                         legal=df["legal"].to_numpy(np.int64), bucket=df["bucket"].to_numpy(np.int64), tree=tree,
                         names=list(names), t=df["t"].to_numpy(np.int64), street=df["street"].to_numpy(np.int64))
        return ds, df
