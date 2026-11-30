"""A vectorised NumPy hand evaluator (5, 6 or 7 cards; Omaha two-plus-three).

A hand's value is one integer: category × 13⁵ + up to five tie-break ranks in base 13, so a larger value always
wins and equal values split. Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush,
6 full house, 7 quads, 8 straight flush.

How it works for N hands at once (N × m card array):
1. rank counts (N × 13) and suit counts (N × 4) by one-hot sums; a 13-bit mask of the ranks present;
2. two precomputed tables over all 8,192 rank masks: the highest straight in the mask (or −1; the wheel A-5 is
   rank 3) and the five highest ranks in the mask;
3. sorting the 13 ranks by (count, rank) gives the multiplicity pattern (4-x, 3-2, 3-1-1, 2-2-x, ...) and the
   group ranks directly; kickers come from the top-5 table applied to the mask with used ranks removed;
4. flushes use the mask of the flush suit's ranks (straight flush via the straight table on that mask).

Correctness is checked in tests/test_evaluator.py: all 2,598,960 five-card hands reproduce the textbook category
counts, and random 7-card hands agree with a slow, independent best-of-21 reference evaluator.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

__all__ = ["evaluate", "evaluate_omaha", "category", "CATEGORY_NAMES", "describe", "percentile_vs_random",
           "evaluate_slow"]

CATEGORY_NAMES = ["high card", "pair", "two pair", "three of a kind", "straight", "flush", "full house",
                  "four of a kind", "straight flush"]
_P13 = np.array([13 ** 4, 13 ** 3, 13 ** 2, 13, 1], dtype=np.int64)
_CAT = 13 ** 5
_AR13 = np.arange(13)
_AR4 = np.arange(4)


@lru_cache(maxsize=1)
def _tables():
    masks = np.arange(8192)
    bits = ((masks[:, None] >> np.arange(13)) & 1).astype(bool)          # (8192, 13), bit r = rank r present
    straight = np.full(8192, -1, dtype=np.int64)
    for hi in range(12, 3, -1):                                         # A-high down to 6-high
        need = sum(1 << r for r in range(hi - 4, hi + 1))
        hit = ((masks & need) == need) & (straight < 0)
        straight[hit] = hi
    wheel = (1 << 12) | 0b1111                                          # A,2,3,4,5
    hit = ((masks & wheel) == wheel) & (straight < 0)
    straight[hit] = 3
    top5 = np.full((8192, 5), 0, dtype=np.int64)
    for m in range(8192):
        rs = [r for r in range(12, -1, -1) if bits[m, r]][:5]
        top5[m, : len(rs)] = rs
    return straight, top5


def evaluate(cards) -> np.ndarray:
    """Values of N hands given as an (N × m) int array (5 ≤ m ≤ 7) or a single 1-d hand."""
    c = np.asarray(cards, dtype=np.int64)
    single = c.ndim == 1
    if single:
        c = c[None, :]
    straight_t, top5_t = _tables()
    N = c.shape[0]
    ranks, suits = c // 4, c % 4
    rc = (ranks[:, :, None] == _AR13).sum(axis=1)          # (N, 13) rank counts
    sc = (suits[:, :, None] == _AR4).sum(axis=1)           # (N, 4) suit counts
    present = rc > 0
    mask = (present * (1 << np.arange(13))).sum(axis=1)

    # sort ranks by (count, rank) descending
    key = rc * 16 + np.arange(13)
    order = np.argsort(-key, axis=1)
    g_rank = order                                     # ranks in group order
    g_cnt = np.take_along_axis(rc, order, axis=1)
    c1, c2 = g_cnt[:, 0], g_cnt[:, 1]
    r1, r2 = g_rank[:, 0], g_rank[:, 1]

    value = np.zeros(N, dtype=np.int64)
    # high card
    hc = top5_t[mask]
    value = np.maximum(value, (hc * _P13).sum(axis=1))
    # one pair: pair rank + 3 kickers
    is_pair = c1 >= 2
    m_wo = mask & ~(1 << r1)
    k = top5_t[m_wo]
    v = 1 * _CAT + r1 * _P13[0] + k[:, 0] * _P13[1] + k[:, 1] * _P13[2] + k[:, 2] * _P13[3]
    value = np.where(is_pair, np.maximum(value, v), value)
    # two pair
    is_tp = (c1 == 2) & (c2 == 2)
    hi_p, lo_p = np.maximum(r1, r2), np.minimum(r1, r2)
    m_wo2 = mask & ~(1 << r1) & ~(1 << r2)
    k2 = top5_t[m_wo2][:, 0]
    v = 2 * _CAT + hi_p * _P13[0] + lo_p * _P13[1] + k2 * _P13[2]
    value = np.where(is_tp, np.maximum(value, v), value)
    # trips (c1 == 3 and no pair besides): kickers = top 2 of remaining
    is_trips = (c1 == 3)
    v = 3 * _CAT + r1 * _P13[0] + k[:, 0] * _P13[1] + k[:, 1] * _P13[2]
    value = np.where(is_trips, np.maximum(value, v), value)
    # straight
    st = straight_t[mask]
    v = 4 * _CAT + st * _P13[0]
    value = np.where(st >= 0, np.maximum(value, v), value)
    # flush / straight flush
    fsuit = np.argmax(sc, axis=1)
    has_flush = sc[np.arange(N), fsuit] >= 5
    if has_flush.any():
        in_suit = (suits == fsuit[:, None])
        fmask = np.zeros(N, dtype=np.int64)
        for j in range(c.shape[1]):
            fmask |= np.where(in_suit[:, j], 1 << ranks[:, j], 0)
        ft = top5_t[fmask]
        v = 5 * _CAT + (ft * _P13).sum(axis=1)
        value = np.where(has_flush, np.maximum(value, v), value)
        sf = straight_t[fmask]
        v = 8 * _CAT + sf * _P13[0]
        value = np.where(has_flush & (sf >= 0), np.maximum(value, v), value)
    # full house: trips + another group of >= 2
    is_fh = (c1 == 3) & (c2 >= 2)
    v = 6 * _CAT + r1 * _P13[0] + r2 * _P13[1]
    value = np.where(is_fh, np.maximum(value, v), value)
    # quads
    is_q = c1 == 4
    kq = top5_t[mask & ~(1 << r1)][:, 0]
    v = 7 * _CAT + r1 * _P13[0] + kq * _P13[1]
    value = np.where(is_q, np.maximum(value, v), value)
    return value[0] if single else value


def category(value) -> np.ndarray:
    return np.asarray(value) // _CAT


def describe(value: int) -> str:
    return CATEGORY_NAMES[int(value) // _CAT]


_OMAHA_HOLE = list(combinations(range(4), 2))
_OMAHA_BOARD = list(combinations(range(5), 3))


def evaluate_omaha(hole4, board5) -> np.ndarray:
    """Omaha: exactly two hole cards and three board cards. hole4 (N × 4), board5 (N × 5)."""
    h = np.atleast_2d(np.asarray(hole4, dtype=np.int64))
    b = np.atleast_2d(np.asarray(board5, dtype=np.int64))
    N = h.shape[0]
    combos = np.empty((N, 60, 5), dtype=np.int64)
    i = 0
    for hi in _OMAHA_HOLE:
        for bi in _OMAHA_BOARD:
            combos[:, i, :2] = h[:, hi]
            combos[:, i, 2:] = b[:, bi]
            i += 1
    vals = evaluate(combos.reshape(-1, 5)).reshape(N, 60)
    return vals.max(axis=1)


@lru_cache(maxsize=8)
def _pair_index(n: int) -> np.ndarray:
    return np.array(list(combinations(range(n), 2)), dtype=np.int64)


@lru_cache(maxsize=2048)
def _board_values(board: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Every two-card holding from the cards not on the board, and its value on this board."""
    used = set(board)
    rest = np.array([x for x in range(52) if x not in used], dtype=np.int64)
    combos = rest[_pair_index(len(rest))]
    b = np.broadcast_to(np.array(board, dtype=np.int64), (len(combos), len(board)))
    return combos, evaluate(np.hstack([combos, b]))


def percentile_vs_random(hole, board, n_samples: int | None = None, rng: np.random.Generator | None = None) -> float:
    """Share of all opponent two-card holdings (from the unseen cards) that this hand beats now, ties counting half.

    This is a made-hand strength on the current board (no future cards): exact by enumeration over every
    opponent combination, or estimated from ``n_samples`` random combinations. The exact version removes only
    the board and our own two cards (card removal), and caches the sorted opponent values per board.
    """
    hole = [int(x) for x in hole]
    board = [int(x) for x in board]
    me = int(evaluate(np.array(hole + board, dtype=np.int64)))
    if n_samples is not None:
        used = set(hole) | set(board)
        rest = np.array([x for x in range(52) if x not in used], dtype=np.int64)
        combos = rest[_pair_index(len(rest))]
        if n_samples < len(combos):
            rng = rng or np.random.default_rng(0)
            combos = combos[rng.choice(len(combos), size=n_samples, replace=False)]
        b = np.broadcast_to(np.array(board, dtype=np.int64), (len(combos), len(board)))
        opp = evaluate(np.hstack([combos, b]))
        return float((np.sum(me > opp) + 0.5 * np.sum(me == opp)) / len(combos))
    combos, vals = _board_values(tuple(board))          # shared by every player who sees this board
    ok = (combos[:, 0] != hole[0]) & (combos[:, 0] != hole[1]) & (combos[:, 1] != hole[0]) & (combos[:, 1] != hole[1])
    v = vals[ok]
    return float((np.sum(me > v) + 0.5 * np.sum(me == v)) / len(v))


def evaluate_slow(cards) -> int:
    """Independent reference: best 5-card value over all 5-subsets, each scored with explicit rules."""
    best = -1
    for five in combinations([int(x) for x in cards], 5):
        best = max(best, _score5(five))
    return best


def _score5(five) -> int:
    ranks = sorted((c // 4 for c in five), reverse=True)
    suits = [c % 4 for c in five]
    flush = len(set(suits)) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_hi = -1
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_hi = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight_hi = 3
    counts = {r: ranks.count(r) for r in uniq}
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    pattern = [g[1] for g in groups]
    gr = [g[0] for g in groups]

    def enc(cat, tb):
        tb = list(tb) + [0] * (5 - len(tb))
        return cat * _CAT + sum(t * int(p) for t, p in zip(tb, _P13))

    if flush and straight_hi >= 0:
        return enc(8, [straight_hi])
    if pattern[0] == 4:
        return enc(7, gr[:2])
    if pattern[:2] == [3, 2]:
        return enc(6, gr[:2])
    if flush:
        return enc(5, ranks)
    if straight_hi >= 0:
        return enc(4, [straight_hi])
    if pattern[0] == 3:
        return enc(3, gr)
    if pattern[:2] == [2, 2]:
        return enc(2, gr)
    if pattern[0] == 2:
        return enc(1, gr)
    return enc(0, ranks)
