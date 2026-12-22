"""Experiment records: every study writes the same machine-readable result format.

results/<EXP_ID>/result.json   one record (schema below) + results/<EXP_ID>/*.csv tables
results/index.json             list of all records' headers (id, title, rq, data_kind, created, headline)
results/terminal_experiments.json   the quant terminal's SDK format (name, metrics, oos, result_kind, ...)

Record schema (``mindreader-results/1``):
    experiment_id, title, research_question, data_kind ("synthetic" | "historical" | "historical-oos" | "analytic"),
    created (UTC ISO), package_version, model_version, git_commit, seeds, config, data_provenance,
    metrics (flat dict of numbers), tables (name -> csv file), headline (one sentence), verdict, notes
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np

from ..version import MODEL_VERSION, SCHEMA_VERSION, __version__

__all__ = ["ROOT", "write_result", "load_index", "to_builtin"]

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"


def to_builtin(x):
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return to_builtin(x.tolist())
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return x


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or None
    except Exception:
        return None


def _git_dirty() -> bool | None:
    """True when code that produces results (src/, scripts/) differs from the recorded commit."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts"],
                             capture_output=True, text=True)
        return bool(out.stdout.strip())
    except Exception:
        return None


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: to_builtin(r.get(k)) for k in cols})


def write_result(exp_id: str, title: str, research_question: str, data_kind: str, metrics: dict, *,
                 tables: dict | None = None, config: dict | None = None, seeds=None, data_provenance=None,
                 headline: str = "", verdict: str | None = None, notes: str = "", oos: bool | None = None,
                 extra: dict | None = None) -> dict:
    out_dir = RESULTS / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table_files = {}
    for name, rows in (tables or {}).items():
        fn = f"{name}.csv"
        _write_csv(out_dir / fn, rows)
        table_files[name] = fn
    rec = {
        "schema": SCHEMA_VERSION, "experiment_id": exp_id, "title": title, "research_question": research_question,
        "data_kind": data_kind, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__, "model_version": MODEL_VERSION, "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "seeds": seeds, "config": config or {}, "data_provenance": data_provenance or {}, "metrics": metrics,
        "tables": table_files, "headline": headline, "verdict": verdict, "notes": notes,
    }
    if extra:
        rec["extra"] = extra
    rec = to_builtin(rec)
    (out_dir / "result.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    _update_index(rec, oos)
    return rec


def load_index() -> list[dict]:
    p = RESULTS / "index.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _update_index(rec: dict, oos: bool | None) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    idx = [r for r in load_index() if r["experiment_id"] != rec["experiment_id"]]
    idx.append({k: rec[k] for k in ("experiment_id", "title", "research_question", "data_kind", "created",
                                    "headline", "verdict", "git_commit")})
    idx.sort(key=lambda r: r["experiment_id"])
    (RESULTS / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    # Quant terminal SDK file (see the quant-terminal repository's sdk/terminal_sdk.py)
    p = RESULTS / "terminal_experiments.json"
    items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    items = [x for x in items if x.get("name") != rec["experiment_id"]]
    flat = {k: v for k, v in rec["metrics"].items() if isinstance(v, (int, float)) and v is not None}
    item = {"name": rec["experiment_id"], "metrics": flat, "logged": rec["created"],
            "result_kind": {"synthetic": "simulation", "historical": "historical_analysis",
                            "historical-oos": "out_of_sample_test", "analytic": "analytic"}.get(rec["data_kind"], rec["data_kind"]),
            "hypothesis": rec["research_question"], "dataset": rec["data_provenance"].get("dataset") if rec["data_provenance"] else None,
            "costs": "not applicable (poker opponent modelling, no trading)"}
    if oos is not None:
        item["oos"] = oos
    if rec.get("verdict"):
        item["verdict"] = rec["verdict"]
    items.append(item)
    items.sort(key=lambda x: x["name"])
    p.write_text(json.dumps(items, indent=1), encoding="utf-8")
