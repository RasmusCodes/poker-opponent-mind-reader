"""Cards as integers 0..51: rank = c // 4 (0 = deuce .. 12 = ace), suit = c % 4 (c, d, h, s)."""
from __future__ import annotations

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"

__all__ = ["RANKS", "SUITS", "card", "card_str", "parse_cards", "cards_str", "full_deck", "hand_class",
           "HAND_CLASSES", "class_index"]


def card(s: str) -> int:
    s = s.strip()
    if len(s) != 2 or s[0].upper() not in RANKS or s[1].lower() not in SUITS:
        raise ValueError(f"bad card {s!r}")
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def card_str(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]


def parse_cards(s: str) -> list[int]:
    """'AhKd', 'Ah Kd', 'Ah,Kd' or '????' (unknown -> [])."""
    s = s.replace(" ", "").replace(",", "")
    if not s or "?" in s:
        return []
    if len(s) % 2:
        raise ValueError(f"bad card string {s!r}")
    return [card(s[i:i + 2]) for i in range(0, len(s), 2)]


def cards_str(cs) -> str:
    return "".join(card_str(int(c)) for c in cs)


def full_deck() -> np.ndarray:
    return np.arange(52, dtype=np.int64)


def _build_classes():
    out = []
    for i in range(12, -1, -1):
        for j in range(12, -1, -1):
            if i == j:
                out.append(RANKS[i] * 2)
            elif i > j:
                out.append(RANKS[i] + RANKS[j] + "s")
            else:
                out.append(RANKS[j] + RANKS[i] + "o")
    return out


# The 169 starting-hand classes in the usual 13×13 grid order (row = first rank, suited above the diagonal).
HAND_CLASSES = _build_classes()
_CLASS_INDEX = {c: i for i, c in enumerate(HAND_CLASSES)}


def hand_class(c1: int, c2: int) -> str:
    r1, r2 = c1 // 4, c2 // 4
    if r1 < r2:
        r1, r2 = r2, r1
    if r1 == r2:
        return RANKS[r1] * 2
    return RANKS[r1] + RANKS[r2] + ("s" if c1 % 4 == c2 % 4 else "o")


def class_index(c1: int, c2: int) -> int:
    return _CLASS_INDEX[hand_class(c1, c2)]
