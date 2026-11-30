"""Poker variants. No-Limit Hold'em is fully supported; Pot-Limit Omaha is supported by the importers, the
evaluator (two-plus-three rule) and the context model, and is the designed extension point for the simulator.

What changes between variants, and where:
* hole cards (2 vs 4): ``evaluator.evaluate`` vs ``evaluator.evaluate_omaha``; preflop strength tables;
* the maximum bet (no limit vs pot limit): ``max_bet`` below, used by the simulator's action abstraction;
* context features are unchanged (families, pressure, position, texture, depth): a PLO raise is still a raise in
  a situation, so the observation model and every estimator carry over; only the tables are re-estimated.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Variant", "NLHE", "PLO", "VARIANTS"]


@dataclass(frozen=True)
class Variant:
    name: str
    hole_cards: int
    pot_limit: bool
    seats: int = 6
    small_blind: float = 0.5
    big_blind: float = 1.0
    starting_stack: float = 100.0

    def max_bet(self, pot: float, to_call: float, stack: float) -> float:
        """Largest legal total commitment for this action (pot limit: call, then raise the pot)."""
        if not self.pot_limit:
            return stack
        return min(stack, to_call + (pot + to_call))


NLHE = Variant("NLHE", hole_cards=2, pot_limit=False)
PLO = Variant("PLO", hole_cards=4, pot_limit=True)
VARIANTS = {"NLHE": NLHE, "PLO": PLO}
