"""Command line: `mindreader <command>`.

    mindreader analyze hands.txt [--player NAME]     profile every player in a hand-history file (PHH, PokerStars, pe-hh)
    mindreader simulate --profile tilter --hands 500 --out hands.jsonl   simulated hands with ground truth
    mindreader experiments                           list recorded experiments
    mindreader reproduce [--only ...]                re-run the studies (see scripts/reproduce.py)
    mindreader serve [--port 8893]                   local API + web terminal
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mindreader", description="Poker opponent modelling")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("file")
    a.add_argument("--player")
    a.add_argument("--format", default="auto")
    s = sub.add_parser("simulate")
    s.add_argument("--profile", default="tilter")
    s.add_argument("--hands", type=int, default=500)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default="synthetic_hands.jsonl")
    s.add_argument("--pehh", action="store_true", help="write pe-hh/1 JSON lines (poker-ecosystem's format)")
    sub.add_parser("experiments")
    r = sub.add_parser("reproduce")
    r.add_argument("--only", nargs="*")
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8893)
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        from .api.server import analyze
        out = analyze(Path(args.file).read_text(encoding="utf-8"), args.format, args.player)
        json.dump(out, sys.stdout, indent=1)
    elif args.cmd == "simulate":
        from .decision.strategies import BaselineAgent
        from .poker.hand import hand_to_json
        from .poker.importers.pehh import hand_to_pehh
        from .sim import OpponentAgent, make_opponent, play_match
        villain = OpponentAgent(make_opponent(args.profile, seed=args.seed))
        hands, nets = play_match(BaselineAgent(seed=args.seed), villain, args.hands, seed=args.seed)
        with open(args.out, "w", encoding="utf-8") as f:
            for h in hands:
                f.write(json.dumps(hand_to_pehh(h) if args.pehh else hand_to_json(h)) + "\n")
        print(f"wrote {len(hands)} hands to {args.out}; baseline hero {nets.mean() * 100:+.1f} bb/100")
    elif args.cmd == "experiments":
        from .experiments.registry import load_index
        for r in load_index():
            print(f"{r['experiment_id']:14s} {r['data_kind']:15s} {r['headline'][:110]}")
    elif args.cmd == "reproduce":
        import subprocess
        root = Path(__file__).resolve().parents[2]
        subprocess.run([sys.executable, str(root / "scripts" / "reproduce.py"), *(["--only", *args.only] if args.only else [])], check=True)
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("mindreader.api.server:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
