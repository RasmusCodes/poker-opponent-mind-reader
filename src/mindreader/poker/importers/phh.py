"""Reader for the Poker Hand History (PHH) format (Kim 2024; https://phh.readthedocs.io).

A ``.phh`` file is one TOML table per hand; a ``.phhs`` file holds many hands as ``[1]``, ``[2]``, ... sections.
Action strings: ``d dh p1 AhKd`` deal hole cards (``????`` = unknown), ``d db 7d5h9d`` deal board cards,
``p3 f`` fold, ``p3 cc`` check/call, ``p3 cbr 4.5`` complete/bet/raise *to* 4.5, ``p1 sm AhKd`` show (or muck).

The parser here is a small line-based reader specialised to these files: about ten times faster than a general
TOML parser on the 4.4M-hand HandHQ subset. ``tests/test_phh.py`` checks it field-for-field against ``tomllib``.
Only no-limit and pot-limit flop games with two-card (hold'em) or four-card (Omaha) hands are converted.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from ..cards import parse_cards
from ..hand import HandRecord

__all__ = ["parse_phh_text", "iter_phh_file", "phh_to_hand", "iter_hands"]

_SECTION = re.compile(r"^\[(\d+)\]\s*$", re.M)
_STR = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _value(raw: str):
    v = raw.strip()
    if "#" in v and not v.startswith(("'", '"', "[")):
        v = v.split("#", 1)[0].strip()
    if v.startswith("["):
        inner = v[1:v.rindex("]")]
        if "'" in inner or '"' in inner:
            return [a or b for a, b in _STR.findall(inner)]
        out = []
        for tok in inner.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok in ("true", "false"):
                out.append(tok == "true")
            else:
                out.append(float(tok) if any(ch in tok for ch in ".eE") else int(tok))
        return out
    if v.startswith(("'", '"')):
        return v[1:-1]
    if v in ("true", "false"):
        return v == "true"
    if re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", v):
        return v
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _parse_block(text: str) -> dict:
    d: dict = {}
    pending_key, pending = None, []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if pending_key is not None:            # continuation of a multi-line array
            pending.append(s)
            if s.endswith("]"):
                d[pending_key] = _value(" ".join(pending))
                pending_key, pending = None, []
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.startswith("[") and not v.rstrip().endswith("]"):
            pending_key, pending = k, [v]
            continue
        d[k] = _value(v)
    return d


def parse_phh_text(text: str) -> list[dict]:
    """All hands in a .phh/.phhs text as dicts (section number kept as '_section')."""
    parts = _SECTION.split(text)
    if len(parts) == 1:
        return [_parse_block(text)]
    out = []
    for j in range(1, len(parts), 2):
        d = _parse_block(parts[j + 1])
        d["_section"] = int(parts[j])
        out.append(d)
    return out


def iter_phh_file(path) -> Iterator[dict]:
    yield from parse_phh_text(Path(path).read_text(encoding="utf-8"))


def phh_to_hand(d: dict, source: str = "phh", hand_id: str | None = None) -> HandRecord | None:
    """Convert one PHH dict into a HandRecord (amounts in big blinds). Returns None for unsupported variants."""
    variant = d.get("variant")
    if variant not in ("NT", "PO"):
        return None
    players = list(d.get("players") or [f"p{i + 1}" for i in range(len(d["starting_stacks"]))])
    n = len(players)
    blinds = [float(x) for x in d.get("blinds_or_straddles", [0] * n)]
    antes = [float(x) for x in d.get("antes", [0] * n)]
    stacks = [float(x) for x in d["starting_stacks"]]
    if n < 2 or len(stacks) != n:
        return None
    positive = [b for b in blinds if b > 0]
    if not positive:
        return None
    bb = blinds[1] if n > 1 and blinds[1] > 0 else max(positive)
    # Normalise to [SB, BB, ...]: in PHH the small blind is p1 except heads-up files that list the BB first.
    order = list(range(n))
    if n == 2 and blinds[0] > blinds[1] > 0:
        order = [1, 0]
        bb = blinds[0]
    pos_of = {old: new for new, old in enumerate(order)}
    hole: dict[int, list[int]] = {}
    events: list = []
    for a in d.get("actions", []):
        a = a.split("#", 1)[0].strip()
        if not a:
            continue
        parts = a.split()
        if parts[0] == "d":
            if parts[1] == "dh":
                idx = pos_of[int(parts[2][1:]) - 1]
                cs = parse_cards(parts[3]) if len(parts) > 3 else []
                if cs:
                    hole[idx] = cs
            elif parts[1] == "db":
                events.append(("board", parse_cards(parts[2])))
            continue
        idx = pos_of[int(parts[0][1:]) - 1]
        op = parts[1]
        if op == "f":
            events.append(("act", idx, "f", 0.0))
        elif op == "cc":
            events.append(("act", idx, "cc", 0.0))
        elif op == "cbr":
            events.append(("act", idx, "cbr", float(parts[2]) / bb))
        elif op == "sm":
            cs = parse_cards(parts[2]) if len(parts) > 2 else []
            if cs:
                hole[idx] = cs
            events.append(("show", idx, cs))
        # 'sd' (draw) and other operations are not used by flop games
    t = None
    if "year" in d and "month" in d and "day" in d:
        t = f"{int(d['year']):04d}-{int(d['month']):02d}-{int(d['day']):02d}T{d.get('time', '00:00:00')}"
    winnings = d.get("winnings")
    hid = hand_id or str(d.get("hand", d.get("_section", "")))
    return HandRecord(
        hand_id=hid, source=source, variant="NLHE" if variant == "NT" else "PLO", time=t, table=d.get("table"),
        players=[players[o] for o in order], stacks=[stacks[o] / bb for o in order],
        blinds=[blinds[o] / bb for o in order], antes=[antes[o] / bb for o in order], events=events, hole=hole,
        winnings=[float(winnings[o]) / bb for o in order] if winnings else None, big_blind=bb,
        meta={"seat_count": d.get("seat_count"), "venue": d.get("venue")})


def iter_hands(paths, source: str = "phh") -> Iterator[HandRecord]:
    for p in paths:
        for d in iter_phh_file(p):
            h = phh_to_hand(d, source=source)
            if h is not None:
                yield h
