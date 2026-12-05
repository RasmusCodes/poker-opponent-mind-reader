"""Build per-decision tables (Parquet) from the public PHH dataset (uoftcprg/phh-dataset, MIT licence).

Two real-data sources are used:

* HandHQ, PokerStars $0.10/$0.25 no-limit hold'em, 1-6 July 2009 (anonymised player ids, timestamps, hole cards
  only when shown at showdown). Only 6-max tables are kept so that positions mean the same thing everywhere.
* Pluribus (Brown & Sandholm, Science 2019): 10,000 six-handed hands between Pluribus and professionals, with
  every player's hole cards recorded. Used where full information matters (true bluff and value shares).

    python -m mindreader.datasets.phh_build --raw data/raw/phh-dataset --out data/processed --workers 8

Output: <out>/<source>/decisions-*.parquet, <out>/<source>/manifest.json (file list with SHA-256, counts,
replay issues, upstream commit). Raw data are never redistributed by this repository.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

COLS = ["hand_key", "t", "table", "n_players", "player", "seat", "order", "street", "family", "action", "path",
        "to_call", "pot", "amount", "legal", "hole_known", "pct", "bucket", "showdown", "stack", "net"]

_T0 = dt.datetime(2009, 7, 1)


def _epoch(t: str | None) -> int:
    if not t:
        return 0
    return int((dt.datetime.fromisoformat(t) - _T0).total_seconds())


def _process_batch(args) -> dict:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    paths, out_path, source, six_max_only, strength = args
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ..poker.importers.phh import iter_phh_file, phh_to_hand
    from ..poker.replay import replay

    cols = {c: [] for c in COLS}
    stats = Counter()
    issues = Counter()
    for p in paths:
        p = Path(p)
        folder_key = 0
        if source == "pluribus":
            m = re.match(r"(\d+)(b?)", p.parent.name)
            folder_key = (int(m.group(1)) * 2 + (1 if m.group(2) else 0)) * 100000
        for d in iter_phh_file(p):
            stats["hands_read"] += 1
            if six_max_only and d.get("seat_count") != 6:
                stats["skipped_not_6max"] += 1
                continue
            h = phh_to_hand(d, source=source)
            if h is None or h.variant != "NLHE":
                stats["skipped_variant"] += 1
                continue
            res = replay(h, strength=strength)
            for iss in res.issues:
                issues[iss.split(" (")[0][:60]] += 1
            if res.issues and any("acts after folding" in x or "unknown" in x for x in res.issues):
                stats["hands_with_errors"] += 1
                continue
            stats["hands_kept"] += 1
            key = int(d["hand"]) if source != "pluribus" else folder_key + int(d.get("hand", 0))
            t = _epoch(h.time)
            if d.get("finishing_stacks"):          # exact: Pluribus logs record every finishing stack
                order = list(range(h.n)) if not (h.n == 2 and d["blinds_or_straddles"][0] > d["blinds_or_straddles"][1]) else [1, 0]
                fs = [float(d["finishing_stacks"][o]) / h.big_blind for o in order]
                net = [fs[i] - h.stacks[i] for i in range(h.n)]
                stats["net_from_stacks"] += 1
            elif res.collected is not None:       # reconstructed from folds / shown hands (rake ignored)
                net = [res.collected[i] - res.contrib[i] for i in range(h.n)]
                stats["net_settled"] += 1
            else:
                net = [float("nan")] * h.n
                stats["net_unknown"] += 1
            for x in res.decisions:
                cols["hand_key"].append(key)
                cols["t"].append(t)
                cols["table"].append(h.table or "")
                cols["n_players"].append(h.n)
                cols["player"].append(x.player)
                cols["seat"].append(x.seat)
                cols["order"].append(x.order)
                cols["street"].append(x.street)
                cols["family"].append(x.family)
                cols["action"].append(x.action)
                cols["path"].append("|".join(x.path))
                cols["to_call"].append(x.to_call)
                cols["pot"].append(x.pot)
                cols["amount"].append(x.amount)
                cols["legal"].append(x.legal_bits)
                cols["hole_known"].append(x.hole_known)
                cols["pct"].append(np.nan if x.percentile is None else x.percentile)
                cols["bucket"].append(x.bucket)
                cols["showdown"].append(x.at_showdown)
                cols["stack"].append(h.stacks[x.seat])
                cols["net"].append(net[x.seat])
            stats["decisions"] += len(res.decisions)
    types = {"hand_key": pa.int64(), "t": pa.int32(), "table": pa.string(), "n_players": pa.int8(),
             "player": pa.string(), "seat": pa.int8(), "order": pa.int16(), "street": pa.int8(), "family": pa.int8(),
             "action": pa.int8(), "path": pa.string(), "to_call": pa.float32(), "pot": pa.float32(),
             "amount": pa.float32(), "legal": pa.int8(), "hole_known": pa.bool_(), "pct": pa.float32(),
             "bucket": pa.int8(), "showdown": pa.bool_(), "stack": pa.float32(), "net": pa.float32()}
    table = pa.table({c: pa.array(cols[c], type=types[c]) for c in COLS})
    pq.write_table(table, out_path, compression="zstd")
    return {"out": str(out_path), "stats": dict(stats), "issues": dict(issues)}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HANDHQ_FOLDERS = {
    "handhq": "PS-2009-07-01_2009-07-23_25NLH_OBFU",     # main study ($0.10/$0.25)
    "handhq50": "PS-2009-07-01_2009-07-23_50NLH_OBFU",   # replication of the hybrid model ($0.25/$0.50), see PREREGISTRATION_HYBRID.md
    "handhq200": "PS-2009-07-01_2009-07-23_200NLH_OBFU", # the fixed type with its own tilt ($1/$2), see PREREGISTRATION_FIXED_TYPE.md
}


def build(raw: Path, out: Path, source: str, workers: int = 6, batch: int = 8, strength: bool = True,
          limit_files: int | None = None) -> dict:
    raw = Path(raw)
    if source in HANDHQ_FOLDERS:
        files = sorted((raw / "data" / "handhq").glob(f"{HANDHQ_FOLDERS[source]}/**/*.phhs"),
                       key=lambda p: int(re.search(r"handhq_(\d+)-", p.name).group(1)))
        six = True
    elif source == "pluribus":
        files = sorted((raw / "data" / "pluribus").glob("**/*.phh"),
                       key=lambda p: (p.parent.name, int(p.stem) if p.stem.isdigit() else 0))
        six = False
    else:
        raise ValueError(source)
    if limit_files:
        files = files[:limit_files]
    dest = Path(out) / source
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("decisions-*.parquet"):
        old.unlink()
    tasks = [(list(map(str, files[i:i + batch])), dest / f"decisions-{i // batch:05d}.parquet", source, six, strength)
             for i in range(0, len(files), batch)]
    t0 = time.time()
    stats, issues, done = Counter(), Counter(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_batch, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            stats.update(r["stats"])
            issues.update(r["issues"])
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"[{source}] {done}/{len(tasks)} batches, {stats['hands_kept']:,} hands, "
                      f"{stats['decisions']:,} decisions, {time.time() - t0:.0f}s", flush=True)
    try:
        commit = subprocess.run(["git", "-C", str(raw), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    manifest = {
        "source": source, "upstream": "https://github.com/uoftcprg/phh-dataset", "upstream_commit": commit,
        "licence": "MIT (phh-dataset)", "built": dt.datetime.now().isoformat(timespec="seconds"),
        "filter": "6-max tables only" if six else "all hands", "strength": strength,
        "stats": dict(stats), "replay_issues": dict(issues.most_common(30)), "seconds": round(time.time() - t0, 1),
        "files": [{"path": str(p.relative_to(raw)).replace("\\", "/"), "sha256": _sha256(p)} for p in files],
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw/phh-dataset")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--source", choices=["handhq", "handhq50", "handhq200", "pluribus", "both", "all"], default="both",
                    help="both = Pluribus + $0.10/$0.25 (main study); all = both + $0.25/$0.50 and $1/$2 (later tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-strength", action="store_true")
    ap.add_argument("--limit-files", type=int)
    a = ap.parse_args(argv)
    groups = {"both": ["pluribus", "handhq"], "all": ["pluribus", "handhq", "handhq50", "handhq200"]}
    for s in groups.get(a.source, [a.source]):
        m = build(Path(a.raw), Path(a.out), s, workers=a.workers, batch=a.batch, strength=not a.no_strength,
                  limit_files=a.limit_files)
        print(json.dumps({k: m[k] for k in ("source", "stats", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
