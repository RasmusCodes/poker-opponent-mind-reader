"""Normalised hand record and decision record shared by every importer, the simulator and the models.

A hand is stored in a minimal PHH-like event form, which every source can be converted to:
    ("board", [cards])                 the next street's board cards (ints)
    ("act", i, kind, to)               player index i: kind "f" fold, "cc" check/call, "cbr" bet/raise TO `to`
                                       (the player's total contribution on this street, in big blinds)
    ("show", i, [cards])               cards shown at showdown ([] = mucked / unknown)
Players are ordered [SB, BB, UTG, ..., BTN]; heads-up [SB/BTN, BB]. All amounts are in big blinds.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

__all__ = ["HandRecord", "Decision", "hand_to_json", "hand_from_json"]


@dataclass
class HandRecord:
    hand_id: str
    source: str
    variant: str = "NLHE"
    time: str | None = None                  # ISO local time as written by the source
    table: str | None = None
    players: list = field(default_factory=list)
    stacks: list = field(default_factory=list)      # starting stacks (bb)
    blinds: list = field(default_factory=list)      # forced blind/straddle posts per player (bb)
    antes: list = field(default_factory=list)       # antes per player (bb)
    events: list = field(default_factory=list)
    hole: dict = field(default_factory=dict)        # player index -> list of card ints (known cards only)
    winnings: list | None = None                    # amount collected per player (bb), when the source has it
    big_blind: float = 1.0                          # size of one big blind in the source's units
    meta: dict = field(default_factory=dict)        # synthetic ground truth etc.

    @property
    def n(self) -> int:
        return len(self.players)

    @property
    def board(self) -> list:
        out = []
        for ev in self.events:
            if ev[0] == "board":
                out.extend(ev[1])
        return out


@dataclass
class Decision:
    hand_id: str
    player: str
    seat: int                     # index in the hand's player order
    order: int                    # decision number within the hand
    street: int
    family: int
    action: int
    path: tuple
    to_call: float
    pot: float
    amount: float                 # chips put in by this action (bb)
    legal_bits: int
    hole_known: bool = False
    percentile: float | None = None   # made-hand percentile vs random holdings at decision time
    bucket: int = -1                  # strength bucket when the hand is known (see context.strength_bucket)
    at_showdown: bool = False         # this player's cards were shown at the end of the hand
    truth: list | None = None         # synthetic: the true action probabilities (6-vector)
    state: int | None = None          # synthetic: the true hidden state


def hand_to_json(h: HandRecord) -> dict:
    d = asdict(h)
    d["hole"] = {str(k): v for k, v in h.hole.items()}
    return d


def hand_from_json(d: dict) -> HandRecord:
    d = dict(d)
    d["hole"] = {int(k): v for k, v in d.get("hole", {}).items()}
    d["events"] = [tuple(e) for e in d.get("events", [])]
    return HandRecord(**d)


def dump_hands(hands, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for h in hands:
            f.write(json.dumps(hand_to_json(h)) + "\n")
