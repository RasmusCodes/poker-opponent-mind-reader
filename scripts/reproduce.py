"""Re-run every study in order and re-export the web data. Deterministic: the same commit gives the same numbers.

    python scripts/reproduce.py                 # assumes data/processed exists (see docs/DATA.md to rebuild it)
    python scripts/reproduce.py --with-data     # also rebuild data/processed from data/raw/phh-dataset
    python scripts/reproduce.py --only synthetic exploitation

Steps and approximate times on a 2026 laptop: synthetic 12 min, exploitation 13 min (8 processes), pluribus 1 min,
real_handhq 55 min, exploratory_real 25 min, replication (H6, $0.25/$0.50) 3 min, decomposition (H7-H9, $0.25/$0.50
7-20 July) 3 min, fixedshare (exploratory, both stakes) 50 min in one process (its six parts can also run side by side:
see the module), fixedtype (H10-H13, $1/$2 1-18 July) 7 min, export 2 min.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

STEPS = [
    ("data", ["-m", "mindreader.datasets.phh_build", "--source", "all"]),
    ("synthetic", ["-m", "mindreader.experiments.synthetic"]),
    ("exploitation", ["-m", "mindreader.experiments.exploitation"]),
    ("pluribus", ["-m", "mindreader.experiments.pluribus"]),
    ("real", ["-m", "mindreader.experiments.real_handhq"]),
    ("exploratory", ["-m", "mindreader.experiments.exploratory_real"]),
    ("replication", ["-m", "mindreader.experiments.replication_hybrid"]),
    ("decomposition", ["-m", "mindreader.experiments.replication_decomposition"]),
    ("fixedshare", ["-m", "mindreader.experiments.exploratory_fixed_share"]),
    ("fixedtype", ["-m", "mindreader.experiments.replication_fixed_type"]),
    ("export", ["-m", "mindreader.export.web"]),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-data", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    for name, args in STEPS:
        if name == "data" and not a.with_data:
            continue
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        print(f"=== {name}: python {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", *args])
        if r.returncode != 0:
            raise SystemExit(f"step {name} failed ({r.returncode})")
        print(f"=== {name} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
