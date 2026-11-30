"""Behavioural states for synthetic opponents, and the policy that turns a state into action probabilities.

Each state is a *behavioural hypothesis*: a parameter vector ("style dials") that maps the situation and the
player's private hand strength h (made-hand percentile against random holdings, 0..1) to probabilities over the
legal actions. Because the generator knows these probabilities exactly, every simulated decision carries its true
action distribution, and estimators can be scored against the truth rather than only against noisy outcomes.

Dials (all on the hand-percentile scale unless stated)
    vpip         share of hands played when nobody has raised (open or limp)
    pfr_ratio    share of the played hands that are raised rather than called
    defend       share of hands continuing against a raise
    three_bet    share of hands re-raising for value against a raise;  bluff3 = re-raise rate with weak hands
    value_thr    postflop: bet for value above this percentile when checked to
    bluff_rate   postflop: probability of betting a weak hand (h < 0.45) when checked to (×1.4 with the initiative)
    big_value / big_bluff   share of value bets / bluffs that use the large size (a sizing tell when they differ)
    call_thr     percentile needed to call a medium bet; price_sens raises it for more expensive calls
    raise_thr    percentile needed to raise a bet for value;  raise_bluff = bluff-raise rate with weak hands
    noise        mixing weight with the uniform distribution over legal actions (unpredictability)
    adapt        strength of adaptation to the opponent's observed tendencies (the exploitative state)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..poker.context import (BET_LARGE, BET_SMALL, CALL, CHECK, FOLD, POST_FACING, POST_UNOPENED, PRE_FACING_RAISE,
                             PRE_OPTION, PRE_UNRAISED, RAISE)

__all__ = ["Style", "ARCHETYPES", "STATE_NAMES", "action_probs", "HeroStats"]

TAU = 0.04


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x / TAU))


@dataclass(frozen=True)
class Style:
    vpip: float
    pfr_ratio: float
    defend: float
    three_bet: float
    bluff3: float
    value_thr: float
    bluff_rate: float
    big_value: float
    big_bluff: float
    call_thr: float
    price_sens: float
    raise_thr: float
    raise_bluff: float
    noise: float
    adapt: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


ARCHETYPES: dict[str, Style] = {
    "tight":         Style(0.16, 0.75, 0.25, 0.06, 0.01, 0.70, 0.08, 0.50, 0.40, 0.62, 0.8, 0.90, 0.02, 0.02),
    "loose":         Style(0.48, 0.35, 0.58, 0.08, 0.02, 0.66, 0.12, 0.40, 0.40, 0.36, 0.6, 0.88, 0.03, 0.03),
    "aggressive":    Style(0.32, 0.85, 0.42, 0.16, 0.06, 0.55, 0.36, 0.60, 0.60, 0.50, 0.8, 0.75, 0.12, 0.03),
    "passive":       Style(0.36, 0.20, 0.52, 0.03, 0.00, 0.82, 0.04, 0.30, 0.30, 0.40, 0.5, 0.95, 0.01, 0.03),
    "bluff_heavy":   Style(0.30, 0.70, 0.40, 0.12, 0.08, 0.76, 0.46, 0.40, 0.78, 0.55, 0.8, 0.85, 0.15, 0.03),
    "value_heavy":   Style(0.26, 0.70, 0.36, 0.08, 0.00, 0.58, 0.03, 0.78, 0.20, 0.55, 0.8, 0.82, 0.01, 0.02),
    "exploitative":  Style(0.28, 0.70, 0.40, 0.10, 0.03, 0.62, 0.20, 0.50, 0.50, 0.50, 0.8, 0.85, 0.05, 0.03, adapt=1.0),
    "unpredictable": Style(0.36, 0.50, 0.46, 0.10, 0.05, 0.60, 0.26, 0.50, 0.50, 0.46, 0.6, 0.80, 0.08, 0.35),
}
STATE_NAMES = list(ARCHETYPES)


class HeroStats:
    """What an adaptive opponent tracks about its opponent: fold-to-bet and bet-when-checked-to frequencies,
    each as a Beta(2, 2)-smoothed online estimate."""

    def __init__(self):
        self.fold_k, self.fold_n = 2.0, 4.0
        self.bet_k, self.bet_n = 2.0, 4.0

    def observe(self, family: int, action: int):
        if family == POST_FACING:
            self.fold_n += 1
            self.fold_k += action == FOLD
        elif family == POST_UNOPENED:
            self.bet_n += 1
            self.bet_k += action in (BET_SMALL, BET_LARGE)

    @property
    def fold_to_bet(self) -> float:
        return self.fold_k / self.fold_n

    @property
    def bet_rate(self) -> float:
        return self.bet_k / self.bet_n


def action_probs(style: Style, family: int, h: float, price: float = 0.25, initiative: bool = False,
                 legal: np.ndarray | None = None, opp: HeroStats | None = None) -> np.ndarray:
    """Probabilities over the 6-action alphabet for one decision (zero outside the legal set)."""
    p = np.zeros(6)
    bluff_rate, call_thr = style.bluff_rate, style.call_thr
    if style.adapt and opp is not None:
        # exploitative adjustment: bluff more into an opponent who folds too much, call lighter against one who
        # bets a lot, and the reverse
        bluff_rate = float(np.clip(bluff_rate + style.adapt * 1.2 * (opp.fold_to_bet - 0.45), 0.0, 0.8))
        call_thr = float(np.clip(call_thr - style.adapt * 0.6 * (opp.bet_rate - 0.35), 0.15, 0.9))
    if family == PRE_UNRAISED:
        cont = _sig(h - (1 - style.vpip))
        rz = cont * _sig(h - (1 - style.vpip * style.pfr_ratio))
        p[RAISE], p[CALL], p[FOLD] = rz, cont - rz, 1 - cont
    elif family == PRE_OPTION:
        rz = _sig(h - (1 - 0.5 * style.vpip * style.pfr_ratio))
        p[RAISE], p[CHECK] = rz, 1 - rz
    elif family == PRE_FACING_RAISE:
        cont = _sig(h - (1 - style.defend))
        rz = min(cont, _sig(h - (1 - style.three_bet))) + style.bluff3 * _sig(0.30 - h) * (1 - cont)
        call = max(cont - min(cont, _sig(h - (1 - style.three_bet))), 0.0)
        p[RAISE], p[CALL] = rz, call
        p[FOLD] = max(1 - rz - call, 0.0)
    elif family == POST_UNOPENED:
        br = bluff_rate * (1.4 if initiative else 1.0)
        val = _sig(h - style.value_thr)
        blf = min(br, 1.0) * _sig(0.45 - h) * (1 - val)
        bet = min(val + blf, 1.0)
        large = (val * style.big_value + blf * style.big_bluff) / max(val + blf, 1e-12)
        p[BET_LARGE], p[BET_SMALL], p[CHECK] = bet * large, bet * (1 - large), 1 - bet
    elif family == POST_FACING:
        thr = call_thr + style.price_sens * (price - 0.25)
        cont = _sig(h - thr)
        val_r = min(cont, _sig(h - style.raise_thr))
        blf_r = style.raise_bluff * _sig(0.35 - h) * (1 - cont)
        p[RAISE] = val_r + blf_r
        p[CALL] = max(cont - val_r, 0.0)
        p[FOLD] = max(1 - p[RAISE] - p[CALL], 0.0)
    else:
        raise ValueError(family)
    if legal is not None:
        p = p * legal
        if not np.any(p > 0):
            p = legal.astype(float)
        p = p / p.sum()
        uni = legal / legal.sum()
    else:
        p = p / p.sum()
        uni = (p > 0) / max((p > 0).sum(), 1)
    return (1 - style.noise) * p + style.noise * uni
