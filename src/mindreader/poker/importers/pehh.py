"""Interoperability with the ``pe-hh/1`` JSON hand format of the sibling project poker-ecosystem.

``pe-hh/1`` stores amounts in thousandths of the unit, players in seat order with a ``position`` label, streets
with actions whose ``to`` is the player's street total. Synthetic pe-hh hands carry the bot's true action
probabilities per action, which map onto this project's alphabet for model evaluation.

Only reading is needed to analyse those corpora here; ``hand_to_pehh`` writes the subset of fields that
poker-ecosystem's readers require, so simulated hands from this project can be analysed there too.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from ..cards import card_str, parse_cards
from ..hand import HandRecord

__all__ = ["pehh_to_hand", "iter_pehh", "hand_to_pehh"]

_ORDER_6 = ["SB", "BB", "UTG", "UTG1", "UTG2", "UTG3", "LJ", "HJ", "CO", "BTN"]


def _pos_rank(pos: str) -> int:
    return _ORDER_6.index(pos) if pos in _ORDER_6 else 99


def pehh_to_hand(d: dict, source: str = "pe-hh") -> HandRecord | None:
    if d.get("schema") != "pe-hh/1" or d.get("game") not in ("NLH", "PLO"):
        return None
    if d.get("board_kind", "single") != "single" or d.get("bomb_pot"):
        return None
    bb = float(d["bb"])
    players = [p for p in d["players"] if not p.get("sitting_out")]
    n = len(players)
    if n < 2:
        return None
    if n == 2:
        players.sort(key=lambda p: 0 if p.get("position") == "BTN" else 1)
    else:
        players.sort(key=lambda p: _pos_rank(p.get("position", "")))
    seat_to_idx = {p["seat"]: i for i, p in enumerate(players)}
    blinds = [0.0] * n
    antes = [0.0] * n
    for post in d.get("posts", []):
        i = seat_to_idx.get(post["seat"])
        if i is None:
            continue
        if post["kind"] in ("ante", "bomb", "dead"):
            antes[i] += post["amount"] / bb
        else:
            blinds[i] += post["amount"] / bb
    events: list = []
    boards = d.get("boards") or [[]]
    board = parse_cards("".join(boards[0])) if boards and boards[0] else []
    dealt = {1: board[:3], 2: board[3:4], 3: board[4:5]}
    street_no = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
    truths = []
    for st in d.get("streets", []):
        sn = street_no[st["name"]]
        if sn > 0:
            events.append(("board", dealt[sn]))
        for a in st["actions"]:
            i = seat_to_idx[a["seat"]]
            t = a["type"]
            if t == "fold":
                events.append(("act", i, "f", 0.0))
            elif t in ("check", "call"):
                events.append(("act", i, "cc", 0.0))
            else:
                events.append(("act", i, "cbr", a["to"] / bb))
            truths.append(a.get("truth"))
    hole = {}
    for p in players:
        if p.get("hole"):
            hole[seat_to_idx[p["seat"]]] = parse_cards("".join(p["hole"]))
    return HandRecord(hand_id=str(d["id"]), source=source, variant="NLHE" if d["game"] == "NLH" else "PLO",
                      time=d.get("time"), table=d.get("table"), players=[p["name"] for p in players],
                      stacks=[p["stack"] / bb for p in players], blinds=blinds, antes=antes, events=events,
                      hole=hole, big_blind=bb / 1000.0, meta={"pe_truth": truths, "synthetic": d.get("synthetic", False)})


def iter_pehh(path) -> Iterator[HandRecord]:
    text = Path(path).read_text(encoding="utf-8")
    items = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    for d in items:
        h = pehh_to_hand(d)
        if h is not None:
            yield h


def hand_to_pehh(h: HandRecord, unit_milli: int = 1000) -> dict:
    """Write a HandRecord as pe-hh/1 (amounts: big blinds × unit_milli; one board; no rake)."""
    n = h.n
    pos = (["BTN", "BB"] if n == 2 else ["SB", "BB"] + _ORDER_6[2:2 + max(0, n - 4)] +
           (["CO"] if n >= 4 else []) + ["BTN"])[:n]
    if n == 3:
        pos = ["SB", "BB", "BTN"]
    to_m = lambda x: int(round(x * unit_milli))
    players = [{"seat": i + 1, "name": h.players[i], "stack": to_m(h.stacks[i]), "position": pos[i],
                "hole": [card_str(c) for c in h.hole.get(i, [])] or None, "hero": False, "sitting_out": False}
               for i in range(n)]
    posts = [{"seat": i + 1, "kind": "sb" if i == 0 and n > 2 or (n == 2 and i == 0) else "bb",
              "amount": to_m(h.blinds[i])} for i in range(n) if h.blinds and h.blinds[i] > 0]
    streets, cur, name_i = [], [], 0
    names = ["preflop", "flop", "turn", "river"]
    street_c = list(h.blinds) if h.blinds else [0.0] * n
    for ev in h.events:
        if ev[0] == "board":
            streets.append({"name": names[name_i], "actions": cur})
            cur, name_i = [], name_i + 1
            street_c = [0.0] * n
        elif ev[0] == "act":
            _, i, k, to = ev
            cur_bet = max(street_c)
            if k == "f":
                cur.append({"seat": i + 1, "type": "fold", "amount": 0, "to": to_m(street_c[i])})
            elif k == "cc":
                pay = max(0.0, cur_bet - street_c[i])
                street_c[i] += pay
                cur.append({"seat": i + 1, "type": "call" if pay > 0 else "check", "amount": to_m(pay),
                            "to": to_m(street_c[i])})
            else:
                pay = to - street_c[i]
                kind = "bet" if cur_bet == 0 else "raise"
                street_c[i] = to
                cur.append({"seat": i + 1, "type": kind, "amount": to_m(pay), "to": to_m(to)})
    streets.append({"name": names[name_i], "actions": cur})
    return {"schema": "pe-hh/1", "id": h.hand_id, "site": "Synthetic" if h.meta.get("synthetic") else h.source,
            "game": "NLH" if h.variant == "NLHE" else "PLO", "limit": "NL" if h.variant == "NLHE" else "PL",
            "currency": "chips", "time": h.time or "", "table": h.table or "", "max_seats": n, "button": n if n > 2 else 1,
            "sb": to_m(0.5), "bb": to_m(1.0), "ante": 0, "bomb_pot": False, "board_kind": "single",
            "players": players, "posts": posts, "streets": streets, "boards": [[card_str(c) for c in h.board]],
            "shown": [], "collected": [], "uncalled": [], "total_pot": 0, "rake": 0,
            "synthetic": bool(h.meta.get("synthetic"))}
