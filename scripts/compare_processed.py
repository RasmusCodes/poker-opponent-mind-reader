"""Compare two builds of the decision tables: every column except `net` must be identical.

    python scripts/compare_processed.py data/processed data/processed_v2
"""
import sys

import duckdb

COLS = ["t", "\"table\"", "n_players", "seat", "street", "family", "action", "path", "to_call", "pot", "amount", "legal",
        "hole_known", "pct", "bucket", "showdown", "stack"]


def main(old, new):
    con = duckdb.connect()
    for src in ("pluribus", "handhq"):
        for tag, d in (("o", old), ("n", new)):
            g = f"{d}/{src}/decisions-*.parquet".replace("\\", "/")
            con.execute(f"CREATE OR REPLACE VIEW {tag} AS SELECT * FROM read_parquet('{g}') "
                        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY hand_key, player, \"order\") = 1")
        cnt = con.execute("SELECT (SELECT COUNT(*) FROM o), (SELECT COUNT(*) FROM n)").fetchone()
        diff_cols = " OR ".join(f"o.{c} IS DISTINCT FROM n.{c}" for c in COLS)
        bad = con.execute(f"""SELECT COUNT(*) FROM o FULL OUTER JOIN n USING (hand_key, player, "order")
                              WHERE o.path IS NULL OR n.path IS NULL OR {diff_cols}""").fetchone()[0]
        net = con.execute("""SELECT COUNT(*), SUM(CASE WHEN ABS(o.net - n.net) > 1e-4 THEN 1 ELSE 0 END)
                             FROM o JOIN n USING (hand_key, player, "order")""").fetchone()
        sym = con.execute("""WITH h AS (SELECT DISTINCT hand_key, player, net FROM n)
                             SELECT SUM(CASE WHEN net <= -20 THEN 1 ELSE 0 END), SUM(CASE WHEN net >= 20 THEN 1 ELSE 0 END) FROM h""").fetchone()
        print(f"{src}: rows old {cnt[0]:,} new {cnt[1]:,}; rows differing outside `net`: {bad:,}; "
              f"`net` changed on {net[1]:,} of {net[0]:,} rows; player-hands with net <= -20 bb: {sym[0]:,}, >= +20 bb: {sym[1]:,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
