from itertools import combinations

import numpy as np
import pytest

from mindreader.poker.cards import card, parse_cards
from mindreader.poker.evaluator import (category, describe, evaluate, evaluate_omaha, evaluate_slow,
                                        percentile_vs_random)

EXPECTED_5 = {8: 40, 7: 624, 6: 3744, 5: 5108, 4: 10200, 3: 54912, 2: 123552, 1: 1098240, 0: 1302540}


def all_five_card_hands():
    for a in range(52):
        for b in range(a + 1, 52):
            rest = np.array(list(combinations(range(b + 1, 52), 3)), dtype=np.int64).reshape(-1, 3)
            if len(rest):
                yield np.hstack([np.full((len(rest), 1), a), np.full((len(rest), 1), b), rest])


@pytest.mark.slow
def test_all_five_card_category_counts():
    counts = np.zeros(9, dtype=np.int64)
    buf, size = [], 0
    for chunk in all_five_card_hands():
        buf.append(chunk)
        size += len(chunk)
        if size > 200_000:
            counts += np.bincount(category(evaluate(np.vstack(buf))), minlength=9)
            buf, size = [], 0
    if buf:
        counts += np.bincount(category(evaluate(np.vstack(buf))), minlength=9)
    assert counts.sum() == 2_598_960
    assert {i: int(c) for i, c in enumerate(counts)} == EXPECTED_5


def test_random_seven_card_hands_match_reference():
    rng = np.random.default_rng(7)
    hands = np.array([rng.choice(52, 7, replace=False) for _ in range(1500)])
    fast = evaluate(hands)
    slow = np.array([evaluate_slow(h) for h in hands])
    assert np.array_equal(fast, slow)


def test_known_orderings():
    v = lambda s: int(evaluate(np.array(parse_cards(s))))
    assert describe(v("AsKsQsJsTs")) == "straight flush"
    assert describe(v("As2s3s4s5d")) == "straight"            # wheel
    assert v("6s2s3s4s5d") > v("As2s3s4s5d")                  # six-high beats the wheel
    assert v("AhAdKcKs2d") > v("AhAdQcQsKd")                  # two pair, higher second pair
    assert v("AhAdKcQsJd") > v("AhAdKcQs9d")                  # kicker
    assert v("2h2d2c3s3d") > v("AhKhQhJh9h")                  # full house beats flush
    assert v("7h7d7c7s2d3c4h") == v("7h7d7c7s4h")             # 7-card = best 5 (kicker 4)


def test_omaha_must_use_two_hole_cards():
    hole = np.array([parse_cards("AhKhQdJd")])
    board = np.array([parse_cards("2h3h4h9c9s")])
    # four hearts in hand + board would be a flush only with 3 board hearts: allowed (2 hole + 3 board hearts)
    assert describe(int(evaluate_omaha(hole, board)[0])) == "flush"
    hole2 = np.array([parse_cards("AhKsQdJc")])
    board2 = np.array([parse_cards("2h3h4h5h9s")])
    # only one heart in hand: no flush in Omaha, even though board has four hearts
    assert describe(int(evaluate_omaha(hole2, board2)[0])) != "flush"


def test_percentile_bounds_and_nuts():
    p = percentile_vs_random(parse_cards("AhKh"), parse_cards("QhJhTh"))
    assert p == 1.0
    p2 = percentile_vs_random(parse_cards("2c7d"), parse_cards("AhKsQd9c8s"))
    assert 0.0 <= p2 < 0.15          # plays the board: ties with every other no-pair hand count half
