"""PokerStars-style text hand histories (cash games, hold'em and Omaha).

Handles the common format:

    PokerStars Hand #123: Hold'em No Limit ($0.10/$0.25 USD) - 2009/07/01 12:00:00 ET
    Table 'Alpha' 6-max Seat #3 is the button
    Seat 1: alice ($25 in chips)
    alice: posts small blind $0.10
    ...
    *** HOLE CARDS ***
    Dealt to hero [Ah Kd]
    carol: raises $0.50 to $0.75
    *** FLOP *** [7d 5h 9d]
    ...
    *** SHOW DOWN ***
    alice: shows [Qs Qd] (a pair of Queens)

Only what the replay needs is extracted; tournament antes, run-it-twice and bomb pots are out of scope (the
sibling project poker-ecosystem has a complete PokerStars parser with pot reconstruction).
"""
from __future__ import annotations

import re
from typing import Iterator

from ..cards import parse_cards
from ..hand import HandRecord

__all__ = ["parse_pokerstars", "iter_pokerstars_hands"]

_HEADER = re.compile(r"^PokerStars (?:Hand|Game) #(\d+):\s*(.*?)\((?:[$€£]?)([\d.]+)/(?:[$€£]?)([\d.]+)[^)]*\)"
                     r"(?:\s*-\s*(\d{4})/(\d{2})/(\d{2}) (\d{1,2}):(\d{2}):(\d{2}))?")
_TABLE = re.compile(r"^Table '([^']*)'.*?Seat #(\d+) is the button")
_SEAT = re.compile(r"^Seat (\d+): (.+?) \([$€£]?([\d.]+) in chips")
_POST = re.compile(r"^(.+?): posts (small blind|big blind|small & big blinds|the ante) [$€£]?([\d.]+)")
_ACT = re.compile(r"^(.+?): (folds|checks|calls|bets|raises)(?: [$€£]?([\d.]+))?(?: to [$€£]?([\d.]+))?")
_STREET = re.compile(r"^\*\*\* (FLOP|TURN|RIVER) \*\*\* (.*)$")
_DEALT = re.compile(r"^Dealt to (.+?) \[([^\]]+)\]")
_SHOW = re.compile(r"^(.+?): shows \[([^\]]+)\]")
_COLLECT = re.compile(r"^(.+?) collected [$€£]?([\d.]+)")


def _split_hands(text: str) -> list[str]:
    blocks, cur = [], []
    for line in text.splitlines():
        if line.startswith(("PokerStars Hand #", "PokerStars Game #")) and cur:
            blocks.append(cur)
            cur = []
        if line.strip() or cur:
            cur.append(line.rstrip())
    if cur:
        blocks.append(cur)
    return ["\n".join(b) for b in blocks]


def parse_pokerstars(block: str, source: str = "pokerstars") -> HandRecord | None:
    lines = [l for l in block.splitlines() if l.strip()]
    if not lines:
        return None
    m = _HEADER.match(lines[0])
    if not m:
        return None
    hand_id, game, sb, bb = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
    variant = "PLO" if "Omaha" in game else "NLHE"
    t = None
    if m.group(5):
        t = f"{m.group(5)}-{m.group(6)}-{m.group(7)}T{int(m.group(8)):02d}:{m.group(9)}:{m.group(10)}"
    table, button = None, None
    seats: list[tuple[int, str, float]] = []
    for l in lines[1:]:
        mt = _TABLE.match(l)
        if mt:
            table, button = mt.group(1), int(mt.group(2))
            continue
        ms = _SEAT.match(l)
        if ms and "*** SUMMARY" not in l:
            seats.append((int(ms.group(1)), ms.group(2), float(ms.group(3))))
        if l.startswith("*** HOLE CARDS") or l.startswith("*** SUMMARY"):
            break
    if not seats or button is None:
        return None
    # seat order starting after the button: SB, BB, ..., BTN
    seats.sort()
    seat_nums = [s[0] for s in seats]
    after = [s for s in seats if s[0] > button] + [s for s in seats if s[0] <= button]
    names = [s[1] for s in after]
    n = len(names)
    if n == 2:   # heads-up: the button is the small blind
        btn = [s for s in seats if s[0] == button]
        other = [s for s in seats if s[0] != button]
        if not btn:
            return None
        after = btn + other
        names = [s[1] for s in after]
    idx = {nm: i for i, nm in enumerate(names)}
    stacks = [s[2] / bb for s in after]
    blinds = [0.0] * n
    antes = [0.0] * n
    hole: dict[int, list[int]] = {}
    events: list = []
    street_contrib = [0.0] * n
    winnings = [0.0] * n
    stage = "pre"
    for l in lines[1:]:
        if l.startswith("*** SUMMARY"):
            break
        mp = _POST.match(l)
        if mp and mp.group(1) in idx and stage == "pre":
            i = idx[mp.group(1)]
            amt = float(mp.group(3)) / bb
            if mp.group(2) == "the ante":
                antes[i] += amt
            elif mp.group(2) == "small & big blinds":
                blinds[i] += amt
            else:
                blinds[i] += amt
            street_contrib[i] = blinds[i]
            continue
        if l.startswith("*** HOLE CARDS"):
            stage = "hole"
            continue
        md = _DEALT.match(l)
        if md and md.group(1) in idx:
            hole[idx[md.group(1)]] = parse_cards(md.group(2))
            continue
        mst = _STREET.match(l)
        if mst:
            cards = re.findall(r"\[([^\]]+)\]", mst.group(2))
            new = parse_cards(cards[-1]) if cards else []
            events.append(("board", new))
            street_contrib = [0.0] * n
            continue
        ma = _ACT.match(l)
        if ma and ma.group(1) in idx:
            i = idx[ma.group(1)]
            verb = ma.group(2)
            if verb == "folds":
                events.append(("act", i, "f", 0.0))
            elif verb in ("checks", "calls"):
                if verb == "calls":
                    street_contrib[i] += float(ma.group(3)) / bb
                events.append(("act", i, "cc", 0.0))
            elif verb == "bets":
                street_contrib[i] += float(ma.group(3)) / bb
                events.append(("act", i, "cbr", street_contrib[i]))
            elif verb == "raises":
                to = float(ma.group(4)) / bb
                street_contrib[i] = to
                events.append(("act", i, "cbr", to))
            continue
        msh = _SHOW.match(l)
        if msh and msh.group(1) in idx:
            i = idx[msh.group(1)]
            cs = parse_cards(msh.group(2))
            hole[i] = cs
            events.append(("show", i, cs))
            continue
        mc = _COLLECT.match(l)
        if mc and mc.group(1) in idx:
            winnings[idx[mc.group(1)]] += float(mc.group(2)) / bb
    return HandRecord(hand_id=hand_id, source=source, variant=variant, time=t, table=table, players=names,
                      stacks=stacks, blinds=blinds, antes=antes, events=events, hole=hole, winnings=winnings,
                      big_blind=bb, meta={"seats": seat_nums, "button": button})


def iter_pokerstars_hands(text: str, source: str = "pokerstars") -> Iterator[HandRecord]:
    for block in _split_hands(text):
        h = parse_pokerstars(block, source=source)
        if h is not None:
            yield h
