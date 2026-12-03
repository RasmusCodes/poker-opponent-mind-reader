"""Optional local API (FastAPI): analyse a hand-history file with the same models the studies use.

    pip install -e ".[api]" && uvicorn mindreader.api.server:app --port 8893
    (or: mindreader serve)

Endpoints (documented in docs/API.md):
    GET  /api/health                    version, model version, available models
    GET  /api/experiments               results/index.json
    GET  /api/experiments/{id}          one experiment record
    POST /api/analyze                   body: {"text": <hand histories>, "format": "phh"|"pokerstars"|"pe-hh"|"auto",
                                         "player": optional name}; returns per-player profiles (posterior means and 90%
                                         intervals for key tendencies) and, for the named player, a filtered state timeline
The web terminal is served at / when web/dist exists.
"""
# no `from __future__ import annotations` here: FastAPI must see the real request-model class, not a string
import json
import tempfile
from pathlib import Path

import numpy as np

from ..bayes.beta_binomial import Beta
from ..experiments.registry import RESULTS, ROOT, load_index
from ..models.dataset import DecisionSet, build_tree
from ..poker.context import ACTIONS, FAMILIES
from ..poker.replay import replay
from ..version import MODEL_VERSION, __version__

TENDENCIES = {
    "vpip": (lambda d: d.street == 0 and d.family in (0, 2), lambda d: d.action in (2, 5)),
    "raise_first_in": (lambda d: d.family == 0 and d.path[2] == "first_in", lambda d: d.action == 5),
    "three_bet": (lambda d: d.family == 2 and d.path[2] == "vs_open", lambda d: d.action == 5),
    "flop_cbet": (lambda d: d.family == 3 and d.street == 1 and d.path[2] == "initiative", lambda d: d.action in (3, 4)),
    "fold_to_flop_bet": (lambda d: d.family == 4 and d.street == 1, lambda d: d.action == 0),
    "river_bet_checked_to": (lambda d: d.family == 3 and d.street == 3, lambda d: d.action in (3, 4)),
}
# population priors (mean, strength) from the HandHQ training period (RQ1-REAL); used when available
_PRIORS = None


def _priors() -> dict:
    global _PRIORS
    if _PRIORS is None:
        _PRIORS = {}
        p = RESULTS / "RQ1-REAL" / "stabilisation.csv"
        if p.exists():
            import csv
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    _PRIORS[r["statistic"]] = (float(r["prior_mean"]), float(r["n_star"]))
    return _PRIORS


def parse(text: str, fmt: str = "auto"):
    from ..poker.importers import iter_pehh, iter_pokerstars_hands, parse_phh_text, phh_to_hand
    t = text.lstrip()
    if fmt == "auto":
        fmt = "pe-hh" if t.startswith(("{", "[")) else ("pokerstars" if t.startswith("PokerStars") else "phh")
    if fmt == "pokerstars":
        return list(iter_pokerstars_hands(text))
    if fmt == "pe-hh":
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write(text)
        return list(iter_pehh(f.name))
    return [h for h in (phh_to_hand(d, source="upload") for d in parse_phh_text(text)) if h is not None]


def analyze(text: str, fmt: str = "auto", player: str | None = None) -> dict:
    hands = parse(text, fmt)
    decisions = []
    for h in hands:
        decisions.extend(replay(h, strength=True).decisions)
    by_player: dict = {}
    for d in decisions:
        by_player.setdefault(d.player, []).append(d)
    pri = _priors()
    profiles = []
    for name, ds in sorted(by_player.items(), key=lambda kv: -len(kv[1])):
        row = {"player": name, "decisions": len(ds), "hands": len({d.hand_id for d in ds}), "tendencies": {}}
        for key, (opp, succ) in TENDENCIES.items():
            if key == "vpip":
                per_hand = {}
                for d in ds:
                    if opp(d):
                        per_hand[d.hand_id] = per_hand.get(d.hand_id, False) or succ(d)
                n, k = len(per_hand), sum(per_hand.values())
            else:
                sel = [d for d in ds if opp(d)]
                n, k = len(sel), sum(1 for d in sel if succ(d))
            m0, s0 = pri.get({"raise_first_in": "pfr"}.get(key, key), (0.5, 2.0))
            post = Beta(max(m0 * s0, 1e-3), max((1 - m0) * s0, 1e-3)).update(k, n)
            lo, hi = post.interval(0.9)
            row["tendencies"][key] = {"opportunities": n, "yes": k, "raw": (k / n) if n else None,
                                      "posterior_mean": post.mean, "ci90": [lo, hi], "prior": [m0, s0]}
        profiles.append(row)
    out = {"hands": len(hands), "decisions": len(decisions), "profiles": profiles, "model_version": MODEL_VERSION}
    if player and player in by_player:
        hm = RESULTS / "RQ2-REAL" / "hmm_model.json"
        if hm.exists():
            m = json.loads(hm.read_text(encoding="utf-8"))
            from ..bayes.hierarchical import ContextTree
            keys = m["cells"]
            index = {k: i for i, k in enumerate(keys)}
            theta = np.asarray(m["theta"])
            A, pi = np.asarray(m["A"]), np.asarray(m["pi"])
            belief = pi.copy()
            timeline, cur, post = [], None, belief
            for d in by_player[player]:
                key = "|".join(d.path)
                while key not in index and "|" in key:
                    key = key.rsplit("|", 1)[0]
                if d.hand_id != cur:
                    if cur is not None:
                        timeline.append({"hand": cur, "post": post.tolist()})
                        belief = post @ A
                    cur, post = d.hand_id, belief.copy()
                lik = theta[:, index[key], d.action]
                post = post * lik / max((post * lik).sum(), 1e-300)
            if cur is not None:
                timeline.append({"hand": cur, "post": post.tolist()})
            out["timeline"] = {"player": player, "model": "RQ2-REAL hmm_model.json", "states": len(pi), "steps": timeline}
    return out


def create_app():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    app = FastAPI(title="Poker Opponent Mind Reader", version=__version__)

    class AnalyzeIn(BaseModel):
        text: str
        format: str = "auto"
        player: str | None = None

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "model_version": MODEL_VERSION,
                "experiments": len(load_index()), "actions": ACTIONS, "families": FAMILIES}

    @app.get("/api/experiments")
    def experiments():
        return load_index()

    @app.get("/api/experiments/{exp_id}")
    def experiment(exp_id: str):
        p = RESULTS / exp_id / "result.json"
        if not p.exists() or ".." in exp_id:
            raise HTTPException(404, "unknown experiment")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.post("/api/analyze")
    def analyze_ep(body: AnalyzeIn):
        if len(body.text) > 20_000_000:
            raise HTTPException(413, "upload at most 20 MB of hand histories")
        return analyze(body.text, body.format, body.player)

    dist = ROOT / "web" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="web")
    return app


try:  # importable without FastAPI installed
    app = create_app()
except ImportError:  # pragma: no cover
    app = None
