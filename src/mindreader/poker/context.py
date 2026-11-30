"""Observation model vocabulary: actions, decision families and the situation (context) of every decision.

A raise is not just a raise: raising first in from the button, raising a river bet, and check-raising a dry flop
are different decisions. Every opponent action is therefore recorded together with the situation it was taken
in, and the models estimate P(action | situation, hidden state).

Action alphabet (6 symbols)
    FOLD, CHECK, CALL, BET_SMALL (≤ 60% of the pot), BET_LARGE (> 60%), RAISE

Decision families (each has a fixed set of legal actions)
    PRE_UNRAISED      preflop, nobody has raised yet (open, limp or fold)        fold / call / raise
    PRE_OPTION        big blind in an unraised pot                               check / raise
    PRE_FACING_RAISE  preflop facing a raise (open, 3-bet, 4-bet...)             fold / call / raise
    POST_UNOPENED     flop/turn/river, no bet yet on this street                check / bet small / bet large
    POST_FACING       flop/turn/river facing a bet or raise                     fold / call / raise

Context path (coarse → fine; every level is a cell of the context tree)
    0 family
    1 street
    2 pressure      preflop: first-in / limped / vs open / vs 3-bet / vs 4-bet+;
                    postflop unopened: had the initiative or not; facing: bet or raise × price bucket
    3 position × players   preflop: EP / CO / BTN / SB / BB; postflop: IP / OOP; heads-up or multiway
    4 texture × depth      board: dry / wet / paired / monotone; stack-to-pot ratio bucket
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ACTIONS", "FOLD", "CHECK", "CALL", "BET_SMALL", "BET_LARGE", "RAISE", "N_ACTIONS", "FAMILIES",
           "FAMILY_LEGAL", "PRE_UNRAISED", "PRE_OPTION", "PRE_FACING_RAISE", "POST_UNOPENED", "POST_FACING",
           "STREETS", "DecisionContext", "board_texture", "price_bucket", "spr_bucket", "depth_bucket_bb",
           "preflop_position", "AGGRESSIVE", "strength_bucket", "STRENGTH_NAMES", "action_group", "N_GROUPS",
           "GROUP_NAMES", "BET_SMALL_MAX_FRAC", "legal_mask_bits"]

ACTIONS = ["fold", "check", "call", "bet_small", "bet_large", "raise"]
FOLD, CHECK, CALL, BET_SMALL, BET_LARGE, RAISE = range(6)
N_ACTIONS = 6
AGGRESSIVE = (BET_SMALL, BET_LARGE, RAISE)
BET_SMALL_MAX_FRAC = 0.60

FAMILIES = ["PRE_UNRAISED", "PRE_OPTION", "PRE_FACING_RAISE", "POST_UNOPENED", "POST_FACING"]
PRE_UNRAISED, PRE_OPTION, PRE_FACING_RAISE, POST_UNOPENED, POST_FACING = range(5)
FAMILY_LEGAL = np.array([
    [1, 0, 1, 0, 0, 1],   # PRE_UNRAISED
    [0, 1, 0, 0, 0, 1],   # PRE_OPTION
    [1, 0, 1, 0, 0, 1],   # PRE_FACING_RAISE
    [0, 1, 0, 1, 1, 0],   # POST_UNOPENED
    [1, 0, 1, 0, 0, 1],   # POST_FACING
], dtype=bool)

STREETS = ["preflop", "flop", "turn", "river"]

# Showdown strength buckets (made-hand percentile against random holdings on the current board)
STRENGTH_NAMES = ["weak", "medium", "strong"]
WEAK_MAX, MEDIUM_MAX = 0.45, 0.80

# Action groups for the strength emission model: what kinds of hands stand behind each kind of action
GROUP_NAMES = ["pre_raise", "pre_call", "post_aggressive", "post_call", "post_check"]
N_GROUPS = len(GROUP_NAMES)


def strength_bucket(percentile: float) -> int:
    if percentile < WEAK_MAX:
        return 0
    if percentile < MEDIUM_MAX:
        return 1
    return 2


def action_group(family: int, action: int) -> int:
    """Group index for the strength model, or −1 when a fold (never reaches showdown) or a preflop check."""
    if family in (PRE_UNRAISED, PRE_OPTION, PRE_FACING_RAISE):
        if action == RAISE:
            return 0
        if action == CALL:
            return 1
        return -1
    if action in AGGRESSIVE:
        return 2
    if action == CALL:
        return 3
    if action == CHECK:
        return 4
    return -1


def legal_mask_bits(mask) -> int:
    return int(sum(1 << i for i, v in enumerate(mask) if v))


def board_texture(board) -> str:
    """dry / wet / paired / mono from the visible board cards (ints)."""
    if not board:
        return "-"
    ranks = [c // 4 for c in board]
    suits = [c % 4 for c in board]
    if max(suits.count(s) for s in set(suits)) >= 3:
        return "mono"
    if len(set(ranks)) < len(ranks):
        return "paired"
    two_tone = max(suits.count(s) for s in set(suits)) == 2
    rs = sorted(set(ranks + ([-1] if 12 in ranks else [])))    # ace also low
    connected = any(rs[i + 2] - rs[i] <= 4 for i in range(len(rs) - 2)) if len(rs) >= 3 else False
    return "wet" if (two_tone or connected) else "dry"


def price_bucket(to_call: float, pot: float) -> str:
    """Bucket the price of a call: to_call / (pot + to_call), where pot already contains the bet being faced.

    A bet of size f·P into pot P costs f/(1+2f): ⅓ pot → 0.20, ½ → 0.25, ¾ → 0.30, pot → 0.33, 2× → 0.40.
    """
    price = to_call / max(pot + to_call, 1e-9)
    if price < 0.22:
        return "small"
    if price < 0.30:
        return "medium"
    if price < 0.36:
        return "large"
    return "over"


def spr_bucket(eff_stack: float, pot: float) -> str:
    spr = eff_stack / max(pot, 1e-9)
    if spr < 2:
        return "spr<2"
    if spr < 6:
        return "spr2-6"
    return "spr>6"


def depth_bucket_bb(eff_stack_bb: float) -> str:
    if eff_stack_bb < 40:
        return "short"
    if eff_stack_bb <= 120:
        return "mid"
    return "deep"


def preflop_position(idx: int, n: int) -> str:
    """Position class from the index in [SB, BB, UTG, ..., BTN] order (heads-up: [SB/BTN, BB])."""
    if n == 2:
        return "BTN" if idx == 0 else "BB"
    if idx == 0:
        return "SB"
    if idx == 1:
        return "BB"
    if idx == n - 1:
        return "BTN"
    if idx == n - 2:
        return "CO"
    return "EP"


@dataclass(frozen=True)
class DecisionContext:
    """Everything observable about a decision before it is made (amounts in big blinds)."""
    family: int
    street: int
    pressure: str
    position: str
    multiway: bool
    texture: str
    depth: str
    to_call: float
    pot: float
    can_raise: bool = True

    def path(self) -> tuple:
        return (FAMILIES[self.family], STREETS[self.street], self.pressure,
                f"{self.position}/{'mw' if self.multiway else 'hu'}", f"{self.texture}/{self.depth}")

    def legal(self) -> np.ndarray:
        m = FAMILY_LEGAL[self.family].copy()
        if not self.can_raise:
            m[RAISE] = False
        return m
