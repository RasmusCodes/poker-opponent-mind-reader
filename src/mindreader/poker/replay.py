"""Replay a hand action by action and emit one Decision per voluntary action, with its full situation.

The replay keeps the betting state that defines a decision's context: pot, amount to call, number of raises
on the street, who had the initiative on the previous street, limpers, players still in, stacks, board.
It also checks chip consistency (nobody puts in more than they have; raises raise) and reports problems
instead of guessing.
"""
from __future__ import annotations

from functools import lru_cache
import json
from importlib import resources

import numpy as np

from .cards import class_index
from .context import (BET_LARGE, BET_SMALL, BET_SMALL_MAX_FRAC, CALL, CHECK, FAMILY_LEGAL, FOLD, POST_FACING,
                      POST_UNOPENED, PRE_FACING_RAISE, PRE_OPTION, PRE_UNRAISED, RAISE, DecisionContext,
                      board_texture, depth_bucket_bb, legal_mask_bits, preflop_position, price_bucket,
                      spr_bucket, strength_bucket)
from .evaluator import percentile_vs_random
from .hand import Decision, HandRecord

__all__ = ["replay", "ReplayResult", "preflop_percentile", "postflop_order"]

EPS = 1e-6


@lru_cache(maxsize=1)
def _preflop_table():
    with resources.files("mindreader.resources").joinpath("preflop_equity.json").open("r", encoding="utf-8") as f:
        d = json.load(f)
    return np.asarray(d["percentile"], dtype=float)


def preflop_percentile(c1: int, c2: int) -> float:
    """Percentile of a starting hand among all 1,326 holdings, ranked by all-in equity against one random hand."""
    return float(_preflop_table()[class_index(c1, c2)])


def postflop_order(n: int) -> list[int]:
    return [1, 0] if n == 2 else list(range(n))


class ReplayResult:
    def __init__(self):
        self.decisions: list[Decision] = []
        self.issues: list[str] = []
        self.showdown: list[int] = []
        self.pot: float = 0.0
        self.contrib: list[float] = []
        self.folded: set = set()
        self.uncalled: tuple | None = None
        self.collected: list | None = None     # pot share per player when the result can be settled, else None


def _settle(hand: HandRecord, res: "ReplayResult", folded: set, board: list) -> list | None:
    """Who collected the pot, reconstructed from the actions (rake and side pots are ignored).

    Everyone else folded: the last player takes the pot. Showdown: the best hand among players whose cards were shown
    takes it (ties split); if no showdown player's cards are known the result is unknown (None). Used for the
    per-hand net result, because the source `winnings` field is missing or zero in most HandHQ hands.
    """
    n = hand.n
    alive = [j for j in range(n) if j not in folded]
    out = [0.0] * n
    if len(alive) == 1:
        out[alive[0]] = res.pot
        return out
    if hand.variant != "NLHE" or len(board) < 5:
        return None
    known = [j for j in alive if j in hand.hole and len(hand.hole[j]) == 2]
    if not known:
        return None
    from .evaluator import evaluate as _ev
    vals = {j: int(_ev(np.array(hand.hole[j] + board[:5], dtype=np.int64))) for j in known}
    best = max(vals.values())
    win = [j for j, v in vals.items() if v == best]
    for j in win:
        out[j] = res.pot / len(win)
    return out


def replay(hand: HandRecord, strength: bool = True, strength_samples: int | None = None,
           rng: np.random.Generator | None = None) -> ReplayResult:
    n = hand.n
    res = ReplayResult()
    stacks = [float(s) for s in hand.stacks]
    antes = list(hand.antes) if hand.antes else [0.0] * n
    blinds = list(hand.blinds) if hand.blinds else ([0.5, 1.0] + [0.0] * (n - 2))
    street_c = [0.0] * n
    total_c = [0.0] * n
    pot_prev = 0.0
    for i in range(n):
        a = min(antes[i], stacks[i])
        stacks[i] -= a
        total_c[i] += a
        pot_prev += a
    for i in range(n):
        b = min(blinds[i], stacks[i])
        stacks[i] -= b
        street_c[i] = b
        total_c[i] += b
    cur_bet = max(street_c) if n else 0.0
    raises = 0
    street = 0
    board: list[int] = []
    folded: set[int] = set()
    allin = {i for i in range(n) if stacks[i] <= EPS}
    last_aggr = None
    prev_aggr = None
    limpers = 0
    order = 0
    pf_order = postflop_order(n)
    strength_cache: dict = {}

    def pct(i: int) -> float | None:
        if not strength or i not in hand.hole or len(hand.hole[i]) != 2:
            return None
        key = (i, street)
        if key not in strength_cache:
            h = hand.hole[i]
            if street == 0:
                strength_cache[key] = preflop_percentile(h[0], h[1])
            else:
                strength_cache[key] = percentile_vs_random(h, board, n_samples=strength_samples, rng=rng)
        return strength_cache[key]

    for ev in hand.events:
        kind = ev[0]
        if kind == "board":
            board = board + list(ev[1])
            pot_prev += sum(street_c)
            street_c = [0.0] * n
            cur_bet = 0.0
            raises = 0
            prev_aggr = last_aggr
            last_aggr = None
            street += 1
            continue
        if kind == "show":
            continue
        if kind != "act":
            res.issues.append(f"unknown event {ev!r}")
            continue
        _, i, act, to = ev
        if i in folded:
            res.issues.append(f"player {i} acts after folding")
            continue
        to_call = max(0.0, cur_bet - street_c[i])
        pot_now = pot_prev + sum(street_c)
        active = [j for j in range(n) if j not in folded]
        can_act = [j for j in active if j not in allin]
        multiway = len(active) > 2
        if street == 0:
            family = (PRE_OPTION if to_call <= EPS else PRE_UNRAISED) if raises == 0 else PRE_FACING_RAISE
            pressure = {PRE_UNRAISED: "first_in" if limpers == 0 else "limped", PRE_OPTION: "option"}.get(
                family, "vs_open" if raises == 1 else ("vs_3bet" if raises == 2 else "vs_4bet+"))
            position = preflop_position(i, n)
        else:
            family = POST_FACING if to_call > EPS else POST_UNOPENED
            if family == POST_UNOPENED:
                pressure = "no_aggr" if prev_aggr is None else ("initiative" if prev_aggr == i else "no_initiative")
            else:
                pressure = ("bet_" if raises <= 1 else "raise_") + price_bucket(to_call, pot_now)
            later = [j for j in pf_order[pf_order.index(i) + 1:] if j in can_act]
            position = "OOP" if later else "IP"
        others = [stacks[j] + street_c[j] for j in active if j != i]
        eff = min(stacks[i] + street_c[i], max(others)) if others else stacks[i]
        texture = board_texture(board) if street > 0 else "-"
        depth = depth_bucket_bb(eff) if street == 0 else spr_bucket(eff, pot_now)
        can_raise = stacks[i] > to_call + EPS and any(j != i for j in can_act)
        ctx = DecisionContext(family, street, pressure, position, multiway, texture, depth, to_call, pot_now,
                              can_raise)
        # map the source action to the alphabet
        amount = 0.0
        if act == "f":
            action = FOLD
        elif act == "cc":
            action = CHECK if to_call <= EPS else CALL
            amount = min(to_call, stacks[i])
        elif act == "cbr":
            to = float(to)
            amount = to - street_c[i]
            if amount > stacks[i] + 1e-4:
                res.issues.append(f"player {i} bets {amount:.3f} with {stacks[i]:.3f} behind")
                amount = stacks[i]
                to = street_c[i] + amount
            if street > 0 and cur_bet <= EPS:
                action = BET_SMALL if amount <= BET_SMALL_MAX_FRAC * pot_now + EPS else BET_LARGE
            elif to > cur_bet + EPS:
                action = RAISE
            else:   # "raise" to no more than the current bet = an all-in call
                action = CALL
        else:
            res.issues.append(f"unknown action {act!r}")
            continue
        legal = ctx.legal()
        if not legal[action]:
            if action == FOLD and family in (POST_UNOPENED, PRE_OPTION):
                res.issues.append("fold when checking was free (recorded as fold, skipped as a decision)")
                folded.add(i)
                continue
            res.issues.append(f"illegal action {action} in family {family}")
        p = pct(i)
        res.decisions.append(Decision(
            hand_id=hand.hand_id, player=hand.players[i], seat=i, order=order, street=street, family=family,
            action=action, path=ctx.path(), to_call=round(to_call, 4), pot=round(pot_now, 4),
            amount=round(amount, 4), legal_bits=legal_mask_bits(legal), hole_known=i in hand.hole and bool(hand.hole[i]),
            percentile=p, bucket=strength_bucket(p) if p is not None else -1))
        order += 1
        # apply
        if action == FOLD:
            folded.add(i)
        elif act == "cc" or action == CALL:
            pay = min(to_call if act == "cc" else amount, stacks[i])
            street_c[i] += pay
            total_c[i] += pay
            stacks[i] -= pay
            if street == 0 and raises == 0 and to_call > EPS:
                limpers += 1
        else:
            street_c[i] += amount
            total_c[i] += amount
            stacks[i] -= amount
            if street_c[i] > cur_bet + EPS:
                raises += 1
                cur_bet = street_c[i]
                last_aggr = i
        if stacks[i] <= EPS:
            allin.add(i)
    # an uncalled bet (the last bet or raise nobody matched, or an all-in excess) goes back to its owner
    if n >= 2:
        order_c = sorted(range(n), key=lambda j: street_c[j], reverse=True)
        top, second = order_c[0], order_c[1]
        excess = street_c[top] - street_c[second]
        if excess > EPS:
            street_c[top] -= excess
            total_c[top] -= excess
            stacks[top] += excess
            res.uncalled = (top, excess)
    res.pot = pot_prev + sum(street_c)
    res.contrib = total_c
    res.collected = _settle(hand, res, folded, board)
    res.folded = folded
    remaining = [j for j in range(n) if j not in folded]
    res.showdown = remaining if len(remaining) >= 2 else []
    sd = set(res.showdown)
    for d in res.decisions:
        d.at_showdown = d.seat in sd
    return res
