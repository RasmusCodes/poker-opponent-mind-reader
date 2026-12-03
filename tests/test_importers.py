import tomllib

import numpy as np
import pytest

from mindreader.poker.context import BET_LARGE, BET_SMALL, CALL, CHECK, FOLD, RAISE
from mindreader.poker.importers.pehh import hand_to_pehh, pehh_to_hand
from mindreader.poker.importers.phh import parse_phh_text, phh_to_hand
from mindreader.poker.importers.pokerstars import iter_pokerstars_hands
from mindreader.poker.replay import replay

PHHS = """[1]
variant = 'NT'
ante_trimming_status = false
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [1, 2, 0, 0, 0, 0]
min_bet = 2
starting_stacks = [38, 199.75, 294.70, 144.45, 318.70, 200]
actions = ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'd dh p4 ????', 'd dh p5 ????', 'd dh p6 ????', 'p3 f', 'p4 f', 'p5 cbr 8', 'p6 f', 'p1 f', 'p2 f']
venue = 'PokerStars'
time = 00:00:00
day = 1
month = 7
year = 2009
hand = 59937793454
seat_count = 6
table = 'ztv6V3FN2bQ9nmJPPdx6nQ'
players = ['a', 'b', 'c', 'd', 'e', 'f']
winnings = [0, 0, 0, 0, 5, 0]

[2]
variant = 'NT'
ante_trimming_status = true
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [50, 100, 0, 0, 0, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
actions = ['d dh p1 TcQc', 'd dh p2 8s4c', 'd dh p3 9c3d', 'd dh p4 Ah4h', 'd dh p5 Th5s', 'd dh p6 6c7s', 'p3 f', 'p4 cbr 210', 'p5 f', 'p6 f', 'p1 cc', 'p2 f', 'd db 7d5h9d', 'p1 cc', 'p4 cc', 'd db 7c', 'p1 cc', 'p4 cc', 'd db Qh', 'p1 cbr 230', 'p4 f']
hand = 0
players = ['MrBlue', 'MrBlonde', 'MrWhite', 'MrPink', 'MrBrown', 'Pluribus']
finishing_stacks = [10310, 9900, 10000, 9790, 10000, 10000]
"""


def test_fast_parser_matches_tomllib():
    fast = parse_phh_text(PHHS)
    ref = tomllib.loads(PHHS)
    for d in fast:
        r = ref[str(d["_section"])]
        for k, v in r.items():
            got = d[k]
            if hasattr(v, "isoformat"):
                assert str(got) == v.isoformat()
            elif isinstance(v, list) and v and isinstance(v[0], float):
                assert np.allclose(got, v)
            else:
                assert got == v, k


def test_uncalled_bet_is_returned_and_net_is_right():
    h = phh_to_hand(parse_phh_text(PHHS)[0], source="t")
    res = replay(h, strength=False)
    # the open to 8 bb units ($8 at $1/$2 = 4 bb) is called by nobody: 3 bb units of it come back
    assert res.uncalled is not None and res.uncalled[0] == 4
    net = [h.winnings[i] - res.contrib[i] for i in range(h.n)]
    assert net[4] == pytest.approx(1.5)          # wins the blinds: +$3 = +1.5 bb
    settled = [res.collected[i] - res.contrib[i] for i in range(h.n)]
    assert np.allclose(settled, net)             # the reconstruction agrees with the source where the source has it
    assert net[0] == pytest.approx(-0.5) and net[1] == pytest.approx(-1.0)
    assert abs(sum(net)) < 1e-9                  # no rake in this hand: chips are conserved


def test_pluribus_hand_contexts_and_finishing_stacks():
    d = parse_phh_text(PHHS)[1]
    h = phh_to_hand(d, source="pluribus")
    res = replay(h, strength=True)
    acts = [(x.player, x.action) for x in res.decisions]
    assert acts[:6] == [("MrWhite", FOLD), ("MrPink", RAISE), ("MrBrown", FOLD), ("Pluribus", FOLD), ("MrBlue", CALL), ("MrBlonde", FOLD)]
    river_bet = [x for x in res.decisions if x.street == 3 and x.player == "MrBlue"][0]
    assert river_bet.action == BET_SMALL and river_bet.path[2] == "no_aggr"
    assert res.decisions[-1].action == FOLD and res.decisions[-1].path[2].startswith("bet_")
    # chips: finishing stacks = start - contributions + pot to the winner (MrBlue wins 2.1+2.1+1 bb = 5.2 bb ... in units)
    bb = h.big_blind
    contrib_units = [c * bb for c in res.contrib]
    pot_units = res.pot * bb
    fin = [d["starting_stacks"][i] - contrib_units[i] for i in range(6)]
    fin[0] += pot_units
    assert np.allclose(fin, d["finishing_stacks"])


PS = """PokerStars Hand #100: Hold'em No Limit ($0.10/$0.25 USD) - 2009/07/01 12:00:00 ET
Table 'Alpha' 6-max Seat #3 is the button
Seat 1: alice ($25 in chips)
Seat 2: bob ($30 in chips)
Seat 3: carol ($20 in chips)
alice: posts small blind $0.10
bob: posts big blind $0.25
*** HOLE CARDS ***
Dealt to carol [Ah Kd]
carol: raises $0.50 to $0.75
alice: folds
bob: calls $0.50
*** FLOP *** [7d 5h 9d]
bob: checks
carol: bets $1
bob: folds
Uncalled bet ($1) returned to carol
carol collected $1.60 from pot
*** SUMMARY ***
"""


PLO = """PokerStars Hand #200: Omaha Pot Limit ($0.25/$0.50 USD) - 2009/07/02 20:00:00 ET
Table 'Beta' 6-max Seat #1 is the button
Seat 1: dan ($50 in chips)
Seat 2: eve ($50 in chips)
Seat 3: fay ($50 in chips)
eve: posts small blind $0.25
fay: posts big blind $0.50
*** HOLE CARDS ***
Dealt to dan [Ah Kh Qd Jd]
dan: raises $1.25 to $1.75
eve: folds
fay: calls $1.25
*** FLOP *** [Th 9h 2c]
fay: checks
dan: bets $3
fay: folds
Uncalled bet ($3) returned to dan
dan collected $3.75 from pot
*** SUMMARY ***
"""


def test_plo_hands_import_and_get_situations():
    h = list(iter_pokerstars_hands(PLO))[0]
    assert h.players == ["eve", "fay", "dan"]        # [SB, BB, button]
    assert h.variant == "PLO" and len(h.hole[2]) == 4
    res = replay(h, strength=True)                  # percentiles are hold'em-only: PLO decisions get none
    assert [x.action for x in res.decisions] == [RAISE, FOLD, CALL, CHECK, BET_LARGE, FOLD]
    assert res.decisions[0].path[:3] == ("PRE_UNRAISED", "preflop", "first_in")
    assert all(x.percentile is None for x in res.decisions)
    net = [res.collected[i] - res.contrib[i] for i in range(h.n)]
    assert net[2] == pytest.approx(3.5 + 0.5) and abs(sum(net)) < 1e-9   # dan wins fay's 3.5 bb + eve's 0.5 bb blind


def test_pokerstars_round_trip_through_pehh():
    hands = list(iter_pokerstars_hands(PS))
    assert len(hands) == 1
    h = hands[0]
    assert h.players == ["alice", "bob", "carol"] and h.hole[2]
    res = replay(h, strength=False)
    assert [x.action for x in res.decisions] == [RAISE, FOLD, CALL, CHECK, BET_LARGE, FOLD]
    back = pehh_to_hand(hand_to_pehh(h))
    res2 = replay(back, strength=False)
    assert [x.action for x in res2.decisions] == [x.action for x in res.decisions]
    assert [x.path for x in res2.decisions] == [x.path for x in res.decisions]
