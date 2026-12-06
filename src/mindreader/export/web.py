"""Export compact JSON for the web terminal (web/public/data) from results/ and the synthetic libraries.

    python -m mindreader.export.web

Every file carries `generated`, `package_version`, `model_version` and the git commit. Raw hand histories are not
exported, except a small sample of hands for the replay view (the PHH dataset is MIT-licensed; player names in
HandHQ are the dataset's own anonymised ids).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pickle
import shutil
from pathlib import Path

import numpy as np

from ..decision.strategies import BaselineAgent, leaf_for
from ..experiments.registry import RESULTS, ROOT, _git_commit, load_index, to_builtin
from ..poker.cards import card_str
from ..poker.context import FAMILIES
from ..sim.archetypes import STATE_NAMES
from ..sim.opponents import PROFILES, make_opponent
from ..sim.sequences import HandLibrary, true_tables
from ..sim.table import OpponentAgent, play_match, to_decisions
from ..version import MODEL_VERSION, __version__

OUT = ROOT / "web" / "public" / "data"
REPO = "https://github.com/RasmusCodes/poker-opponent-mind-reader"


def _num(v: str):
    if v in ("", None):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except ValueError:
        return v


def read_table(exp_id: str, name: str) -> list[dict]:
    p = RESULTS / exp_id / f"{name}.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_result(exp_id: str) -> dict | None:
    p = RESULTS / exp_id / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ci(v):
    return json.loads(v) if isinstance(v, str) else v


def _hybrid_decomposition() -> list[dict]:
    """The hybrid's decomposition, one row per variant (difference from static, 95% CI): post-hoc at both stakes on the
    5-6 July test days (nl25, nl50) and its pre-registered re-test on $0.25/$0.50, 7-18 July (jul, REP-DECOMP-50NL)."""
    rows: dict[str, dict] = {}
    for exp, table, stake in (("EXP-HYBRID", "decomposition", "nl25"), ("REP-HYBRID-50NL", "posthoc_decomposition", "nl50"),
                              ("REP-DECOMP-50NL", "decomposition", "jul")):
        for r in read_table(exp, table):
            row = rows.setdefault(r["variant"], {"variant": r["variant"]})
            row.update({f"{stake}_diff": r["mean_diff"], f"{stake}_ci": _ci(r["ci95"]),
                        f"{stake}_test_log_loss": r["test_log_loss"]})
            if "share_of_gain" in r:
                row.update({f"{stake}_share": r["share_of_gain"], f"{stake}_share_ci": _ci(r["share_ci95"])})
    return list(rows.values())


def _decomposition_windows() -> list[dict]:
    """REP-DECOMP-50NL secondary analyses: each 6-day window alone and the long 7-20 July window."""
    def label(w: str) -> str:
        return {"W2": "7-12 July", "W3": "13-18 July"}.get(w, "7-20 July, long window" if w.startswith("7-20") else w)

    rows = read_table("REP-DECOMP-50NL", "by_window") + read_table("REP-DECOMP-50NL", "long_window")
    return [{**r, "window": label(r["window"]), "ci95": _ci(r["ci95"]), "share_ci95": _ci(r["share_ci95"])} for r in rows]


def _with_intervals(rows: list[dict], keys: tuple) -> list[dict]:
    """Rows with their interval columns (JSON strings in the CSVs) turned into [lo, hi] lists."""
    out = []
    for r in rows:
        r = dict(r)
        for k in keys:
            try:
                r[k] = _ci(r.get(k))
            except ValueError:                       # an interval that could not be computed
                r[k] = None
        out.append(r)
    return out


def _fixed_share() -> dict:
    """EXP-FIXED-SHARE (exploratory): the fixed type's share of the hybrid's gain under each check, the differences
    between stakes, players split by history, and how much of each HMM's state signal lies between players."""
    cis = ("hybrid_ci95", "fixed_ci95", "switching_minus_fixed_ci95", "share_ci95")
    return {"shares": _with_intervals(read_table("EXP-FIXED-SHARE", "shares"), cis),
            "history": _with_intervals(read_table("EXP-FIXED-SHARE", "by_history"), cis),
            "differences": _with_intervals(read_table("EXP-FIXED-SHARE", "stake_differences"),
                                           ("share_fixed_ci95", "fixed_minus_static_ci95", "switching_minus_fixed_ci95")),
            "structure": read_table("EXP-FIXED-SHARE", "state_structure")}


def _fixed_type() -> dict:
    """REP-FIXED-200NL (H10-H13, pre-registered, $1/$2): each model against static, the history thirds, the windows,
    the tilt grid, each window alone and how much of each window's state signal lies between players."""
    exp = "REP-FIXED-200NL"
    return {"comparisons": _with_intervals(read_table(exp, "comparisons"), ("ci95",)),
            "models": _with_intervals(read_table(exp, "models"), ("ci95", "share_ci95")),
            "history": read_table(exp, "history"), "windows": read_table(exp, "windows"),
            "rho_grid": read_table(exp, "rho_grid"),
            "by_window": _with_intervals(read_table(exp, "by_window"), ("ci95", "share_ci95")),
            "structure": read_table(exp, "state_structure")}


def _stamp() -> dict:
    return {"generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "package_version": __version__,
            "model_version": MODEL_VERSION, "git_commit": _git_commit()}


def _write(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(to_builtin({**_stamp(), **obj}), separators=(",", ":")), encoding="utf-8")
    print(f"wrote {name} ({(OUT / name).stat().st_size / 1024:.0f} KB)")


def player_profiles(players: list[str]) -> list[dict]:
    """Counts (yes, opportunities) of the pre-registered statistics for a few anonymised real players, per period.
    The terminal turns them into Beta posteriors with the pool's empirical-Bayes prior (RQ1-REAL)."""
    processed = ROOT / "data" / "processed"
    if not (processed / "handhq" / "manifest.json").exists():
        return []
    from ..datasets.handhq import PERIODS, HandHQ
    from ..experiments.real_handhq import STATS
    hq = HandHQ(processed)
    hq.con.execute("CREATE OR REPLACE TEMP TABLE pp(player VARCHAR)")
    hq.con.executemany("INSERT INTO pp VALUES (?)", [(p,) for p in players])
    out = {p: {"player": p, "stats": {}} for p in players}
    for name, (unit, opp, succ) in STATS.items():
        for period, (t0, t1) in PERIODS.items():
            if unit == "hand":
                q = f"""SELECT player, SUM(y), COUNT(*) FROM (SELECT player, hand_key, MAX(CASE WHEN {succ} THEN 1 ELSE 0 END) AS y
                        FROM d WHERE street = 0 AND {opp} AND t >= {t0} AND t < {t1} AND player IN (SELECT player FROM pp)
                        GROUP BY player, hand_key) GROUP BY player"""
            else:
                q = f"""SELECT player, SUM(CASE WHEN {succ} THEN 1 ELSE 0 END), COUNT(*) FROM d
                        WHERE {opp} AND t >= {t0} AND t < {t1} AND player IN (SELECT player FROM pp) GROUP BY player"""
            for p, k, n in hq.con.execute(q).fetchall():
                out[p]["stats"].setdefault(name, {})[period] = [int(k), int(n)]
    return [out[p] for p in players]


def export_meta() -> None:
    exps = []
    for rec in load_index():
        r = read_result(rec["experiment_id"])
        if r is None or rec["experiment_id"].endswith("-QUICK"):
            continue
        exps.append({k: r.get(k) for k in ("experiment_id", "title", "research_question", "data_kind", "headline", "verdict",
                                           "created", "git_commit", "metrics", "tables", "config", "seeds",
                                           "data_provenance", "notes")})
    prov = {}
    for src in ("handhq", "handhq50", "handhq200", "pluribus"):
        p = ROOT / "data" / "processed" / src / "manifest.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            prov[src] = {k: m.get(k) for k in ("source", "upstream", "upstream_commit", "licence", "filter", "stats", "built")}
    _write("meta.json", {"title": "Poker Opponent Mind Reader", "version": __version__, "model_version": MODEL_VERSION,
                         "repo": REPO, "experiments": exps, "provenance": prov})


def export_lab() -> None:
    lib = HandLibrary.load(ROOT / "data" / "synthetic" / "libraries.pkl")
    theta, phi = true_tables(lib)
    with open(ROOT / "data" / "synthetic" / "rq5_models.pkl", "rb") as f:
        m = pickle.load(f)
    rng = np.random.default_rng(7)
    libs = []
    for s in STATE_NAMES:
        hands = lib.hands[s]
        pick = rng.choice(len(hands), size=min(400, len(hands)), replace=False)
        libs.append([[[int(d[0]), int(d[1]), int(d[2]), int(d[4]), int(bool(d[5]))] for d in hands[i]] for i in pick])
    profiles = {k: {"states": [STATE_NAMES.index(s) for s in v.states],
                    "duration": None if not np.isfinite(v.duration) else v.duration} for k, v in PROFILES.items()
                if not v.tilt_states}
    _write("lab.json", {"states": STATE_NAMES, "tree": lib.tree.to_json(), "theta_true": np.round(theta, 5),
                        "phi_true": np.round(phi, 5), "theta_pop": np.round(m["theta_pop"], 5),
                        "hmm": {"pi": np.round(m["hmm"]["pi"], 6), "A": np.round(m["hmm"]["A"], 6),
                                "theta": np.round(m["hmm"]["theta"], 5), "phi": np.round(m["hmm"]["phi"], 5),
                                "labels": [p["label"] for p in m["hmm_profiles"]], "profiles": m["hmm_profiles"]},
                        "libraries": libs, "profiles": profiles, "families": FAMILIES})


def _hand_json(h, decisions, lib_tree=None) -> dict:
    out = {"id": h.hand_id, "source": h.source, "players": h.players, "stacks": [round(s, 2) for s in h.stacks],
           "hole": {str(k): [card_str(c) for c in v] for k, v in h.hole.items()},
           "board": [card_str(c) for c in h.board],
           "events": [[e[0], e[1] if e[0] != "board" else [card_str(c) for c in e[1]], *(list(e[2:]) if e[0] == "act" else
                       ([[card_str(c) for c in e[2]]] if e[0] == "show" else []))] for e in h.events],
           "decisions": []}
    for d in decisions:
        row = {"seat": d.seat, "player": d.player, "street": d.street, "family": d.family, "action": d.action,
               "path": "|".join(d.path), "pct": None if d.percentile is None else round(d.percentile, 3), "bucket": d.bucket,
               "to_call": d.to_call, "pot": d.pot, "amount": d.amount}
        if lib_tree is not None:
            row["leaf"] = leaf_for(lib_tree, d.path)
        if d.truth is not None:
            row["truth"] = [round(x, 4) for x in d.truth]
        if d.state is not None:
            row["state"] = d.state
        out["decisions"].append(row)
    if "net" in h.meta:
        out["net"] = [round(x, 2) for x in h.meta["net"]]
    return out


def export_replay(n_hands: int = 160) -> None:
    lib = HandLibrary.load(ROOT / "data" / "synthetic" / "libraries.pkl")
    sessions = {}
    for prof, seed in (("bluff_value_switcher", 11), ("fast_switcher", 12), ("tilter", 13)):
        villain = OpponentAgent(make_opponent(prof, seed=seed))
        hands, nets = play_match(BaselineAgent(seed=seed), villain, n_hands, seed=seed)
        sessions[prof] = [_hand_json(h, to_decisions(h), lib.tree) for h in hands]
    # Pluribus sample: hands with at least one postflop bet and a showdown, first 40 in file order
    from ..poker.importers.phh import iter_phh_file, phh_to_hand
    from ..poker.replay import replay
    plu = []
    root = ROOT / "data" / "raw" / "phh-dataset" / "data" / "pluribus"
    for p in sorted(root.glob("1*/*.phh"))[:2000]:
        for d in iter_phh_file(p):
            h = phh_to_hand(d, source="pluribus")
            res = replay(h)
            if res.showdown and any(x.street > 0 and x.action in (3, 4, 5) for x in res.decisions):
                j = _hand_json(h, res.decisions)
                j["file"] = str(p.relative_to(ROOT / "data" / "raw" / "phh-dataset")).replace("\\", "/")
                plu.append(j)
        if len(plu) >= 40:
            break
    _write("replay.json", {"synthetic": sessions, "pluribus": plu,
                           "note": "Synthetic sessions: baseline hero vs the named opponent profile (seeds 11-13). "
                                   "Pluribus hands from phh-dataset (MIT), every hole card known."})


def export_results() -> None:
    real = {k: read_table(*k.split(":")) for k in []}
    real = {
        "stabilisation": read_table("RQ1-REAL", "stabilisation"), "cells": read_table("RQ1-REAL", "cells"),
        "reliability_curves": read_table("RQ1-REAL", "reliability_curves"),
        "model_scores": read_table("RQ2-REAL", "model_scores"), "comparisons": read_table("RQ2-REAL", "comparisons"),
        "hmm_states": read_table("RQ2-REAL", "hmm_states"), "calibration": read_table("RQ2-REAL", "calibration"),
        "lambda_curve": read_table("RQ3-REAL", "lambda_curve"), "cold_scores": read_table("RQ4-REAL", "cold_scores"),
        "hybrid": read_table("EXP-HYBRID", "rho_grid"), "hybrid_decomposition": _hybrid_decomposition(),
        "decomposition_windows": _decomposition_windows(), "fixed_share": _fixed_share(), "fixed_type": _fixed_type(),
        "tilt": read_table("EXP-TILT", "residual_aggression"),
        "tilt_comparisons": read_table("EXP-TILT", "comparisons"),
        "records": {k: read_result(k) for k in ("RQ1-REAL", "RQ2-REAL", "RQ3-REAL", "RQ4-REAL", "EXP-HYBRID", "EXP-TILT",
                                                 "REP-HYBRID-50NL", "REP-DECOMP-50NL", "EXP-FIXED-SHARE",
                                                 "REP-FIXED-200NL")},
    }
    tl = RESULTS / "RQ2-REAL" / "timelines.json"
    if tl.exists():
        real["timelines"] = json.loads(tl.read_text(encoding="utf-8"))
        real["player_profiles"] = player_profiles([t["player"] for t in real["timelines"]["timelines"]])
    _write("real.json", real)
    _write("synthetic.json", {
        "rq1": {"beta_concentration": read_table("RQ1-SYN", "beta_concentration"),
                "identification": read_table("RQ1-SYN", "identification"), "kl_rates": read_table("RQ1-SYN", "kl_rates")},
        "rq2": read_table("RQ2-SYN", "phase_diagram"),
        "rq3": {"best_lambda": read_table("RQ3-SYN", "best_lambda"), "curves": read_table("RQ3-SYN", "lambda_curves")},
        "rq4": {"learning_curves": read_table("RQ4-SYN", "learning_curves"), "model_size": read_table("RQ4-SYN", "model_size")},
        "records": {k: read_result(k) for k in ("RQ1-SYN", "RQ2-SYN", "RQ3-SYN", "RQ4-SYN")}})
    _write("strategy.json", {"bb100": read_table("RQ5-SYN", "bb100"), "paired": read_table("RQ5-SYN", "paired_differences"),
                             "hmm_states": read_table("RQ5-SYN", "trained_hmm_states"), "record": read_result("RQ5-SYN")})
    _write("pluribus.json", {"players": read_table("PLU-SHOWDOWN", "players"), "by_street": read_table("PLU-SHOWDOWN", "by_street"),
                             "record": read_result("PLU-SHOWDOWN")})
    # raw records + CSVs for the download buttons
    dst = OUT / "results"
    if dst.exists():
        shutil.rmtree(dst)
    for rec in load_index():
        eid = rec["experiment_id"]
        if eid.endswith("-QUICK"):
            continue
        src = RESULTS / eid
        (dst / eid).mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.json"):
            shutil.copy2(f, dst / eid / f.name)
        for f in src.glob("*.csv"):
            shutil.copy2(f, dst / eid / f.name)


def main() -> None:
    export_meta()
    export_results()
    export_lab()
    export_replay()


if __name__ == "__main__":
    main()
