"""A heads-up no-limit hold'em table with real cards and a discrete bet menu.

Seats: 0 = small blind / button (acts first preflop, last after the flop), 1 = big blind. Blinds 0.5 / 1, effective
stacks drawn per hand from ``stacks`` so that stack depth varies. Bet menu (the action abstraction):
    preflop  open to 2.5 bb (raise a limp to 3.5 bb), re-raise to 3× the current bet, all-in when that is most of a stack
    postflop bet ⅓ pot (BET_SMALL) or ¾ pot (BET_LARGE), raise to 3× the bet; at most 4 raises per street
Hand strength shown to the agents is the made-hand percentile against random holdings (``replay`` uses the same
definition), so a synthetic opponent's policy and the observation model speak the same language.

Every hand comes back as a ``HandRecord`` (the same form the importers produce) plus a log with each decision's
true action probabilities and the acting opponent's hidden state, and ``to_decisions`` runs the shared replay so
synthetic and real hands get identical situation encodings.
"""
from __future__ import annotations

import numpy as np

from ..poker.context import (BET_LARGE, BET_SMALL, BET_SMALL_MAX_FRAC, CALL, CHECK, FAMILY_LEGAL, FOLD, POST_FACING,
                             POST_UNOPENED, PRE_FACING_RAISE, PRE_OPTION, PRE_UNRAISED, RAISE)
from ..poker.evaluator import evaluate, percentile_vs_random
from ..poker.hand import HandRecord
from ..poker.replay import preflop_percentile, replay
from .archetypes import STATE_NAMES
from .opponents import LatentOpponent

__all__ = ["HeadsUpTable", "OpponentAgent", "to_decisions", "play_match"]

EPS = 1e-9


class OpponentAgent:
    """Adapter: a LatentOpponent behind the table's agent protocol."""

    def __init__(self, opponent: LatentOpponent, name: str = "villain"):
        self.opp = opponent
        self.name = name
        self.seat = None
        self.last_net = None

    def new_hand(self, seat: int, info: dict) -> None:
        self.seat = seat
        self.opp.new_hand(self.last_net)

    def decide(self, obs: dict):
        return self.opp.decide(obs)

    def observe(self, seat: int, obs: dict, action: int) -> None:
        if seat != self.seat:
            self.opp.observe_opponent(obs["family"], action)

    def end_hand(self, result: dict) -> None:
        self.last_net = result["net"][self.seat]

    @property
    def hidden_state(self) -> int:
        return self.opp.global_state


class HeadsUpTable:
    def __init__(self, stacks=(30.0, 60.0, 100.0, 150.0), seed: int = 0, strength_samples: int | None = None):
        self.stacks = tuple(stacks)
        self.rng = np.random.default_rng(seed)
        self.strength_samples = strength_samples

    def _strength(self, hole, board) -> float:
        if not board:
            return preflop_percentile(int(hole[0]), int(hole[1]))
        return percentile_vs_random(hole, board, n_samples=self.strength_samples, rng=self.rng)

    def play_hand(self, agents, names, hand_id: str, deck=None, stack: float | None = None) -> tuple[HandRecord, list]:
        deck = self.rng.permutation(52) if deck is None else np.asarray(deck)
        hole = [list(map(int, deck[0:2])), list(map(int, deck[2:4]))]
        board_all = list(map(int, deck[4:9]))
        stack = float(self.rng.choice(self.stacks)) if stack is None else float(stack)
        start = [stack, stack]
        stacks = [stack - 0.5, stack - 1.0]
        street_c = [0.5, 1.0]
        total_c = [0.5, 1.0]
        pot_prev = 0.0
        events, log = [], []
        folded = None
        prev_aggr = None
        for i, ag in enumerate(agents):
            ag.new_hand(i, {"hand_id": hand_id, "stack": stack})
        board: list[int] = []
        for street in range(4):
            if street > 0:
                new = board_all[:3] if street == 1 else [board_all[street + 1]]
                board = board + new
                events.append(("board", new))
                pot_prev += sum(street_c)
                street_c = [0.0, 0.0]
            if min(stacks) <= EPS:        # someone is all-in: run the board out
                continue
            strengths = [self._strength(hole[0], board), self._strength(hole[1], board)]
            cur_bet = max(street_c)
            raises = 0
            last_aggr = None
            acted: set = set()
            i = 0 if street == 0 else 1
            limpers = 0
            while True:
                if len(acted) == 2 and abs(street_c[0] - street_c[1]) < EPS:
                    break
                if stacks[i] <= EPS:
                    acted.add(i)
                    if len(acted) == 2 or stacks[1 - i] <= EPS:
                        break
                    i = 1 - i
                    continue
                to_call = max(0.0, cur_bet - street_c[i])
                pot_now = pot_prev + sum(street_c)
                if street == 0:
                    family = (PRE_OPTION if to_call <= EPS else PRE_UNRAISED) if raises == 0 else PRE_FACING_RAISE
                else:
                    family = POST_FACING if to_call > EPS else POST_UNOPENED
                legal = FAMILY_LEGAL[family].copy()
                can_raise = stacks[i] > to_call + EPS and stacks[1 - i] > EPS and raises < 4
                if not can_raise:
                    legal[[RAISE]] = False
                obs = {"seat": i, "street": street, "family": family, "to_call": to_call, "pot": pot_now,
                       "stack": stacks[i], "opp_stack": stacks[1 - i], "price": to_call / max(pot_now + to_call, EPS),
                       "h": strengths[i], "hole": hole[i], "board": list(board), "initiative": prev_aggr == i,
                       "raises": raises, "legal": legal, "limpers": limpers, "hand_id": hand_id,
                       "street_c": street_c[i], "opp_street_c": street_c[1 - i]}
                a, probs = agents[i].decide(obs)
                if not legal[a]:
                    raise RuntimeError(f"agent {agents[i]} chose illegal action {a} in family {family}")
                # translate the abstract action into chips
                if a == FOLD:
                    kind, to, pay = "f", 0.0, 0.0
                elif a in (CHECK, CALL):
                    pay = min(to_call, stacks[i])
                    kind, to = "cc", street_c[i] + pay
                else:
                    if a == BET_SMALL:
                        target = street_c[i] + (1 / 3) * pot_now
                    elif a == BET_LARGE:
                        target = street_c[i] + 0.75 * pot_now
                    elif street == 0 and raises == 0:
                        target = 2.5 if to_call > EPS else 3.5
                    else:
                        target = 3.0 * cur_bet
                    target = min(target, street_c[i] + stacks[i])
                    if street_c[i] + stacks[i] - target < 0.3 * (pot_now + 2 * target - street_c[i]):
                        target = street_c[i] + stacks[i]           # shove instead of leaving a sliver behind
                    pay = target - street_c[i]
                    kind, to = "cbr", target
                    if a in (BET_SMALL, BET_LARGE):   # label by the size actually bet (stack caps can change it)
                        a = BET_SMALL if pay <= BET_SMALL_MAX_FRAC * pot_now + EPS else BET_LARGE
                events.append(("act", i, kind, round(to, 6)))
                log.append({"seat": i, "action": a, "probs": np.round(probs, 6).tolist(), "h": strengths[i],
                            "state": getattr(agents[i], "hidden_state", None)})
                for ag in agents:
                    ag.observe(i, obs, a)
                if a == FOLD:
                    folded = i
                    break
                street_c[i] += pay
                total_c[i] += pay
                stacks[i] -= pay
                if kind == "cbr" and street_c[i] > cur_bet + EPS:
                    raises += 1
                    cur_bet = street_c[i]
                    last_aggr = i
                    acted = {i}
                else:
                    acted.add(i)
                    if street == 0 and raises == 0 and a == CALL:
                        limpers += 1
                i = 1 - i
            if folded is not None:
                break
            prev_aggr = last_aggr
        # settle: uncalled excess goes back
        matched = min(total_c)
        refund = [total_c[0] - matched, total_c[1] - matched]
        pot = 2 * matched
        final = [stacks[0] + refund[0], stacks[1] + refund[1]]
        showdown = folded is None
        if folded is not None:
            final[1 - folded] += pot
            winner = [1 - folded]
        else:
            while len(board) < 5:
                nxt = board_all[len(board)]
                board.append(nxt)
                events.append(("board", [nxt]))
            v = [int(evaluate(np.array(hole[k] + board))) for k in range(2)]
            if v[0] == v[1]:
                final[0] += pot / 2
                final[1] += pot / 2
                winner = [0, 1]
            else:
                w = 0 if v[0] > v[1] else 1
                final[w] += pot
                winner = [w]
            for k in range(2):
                events.append(("show", k, hole[k]))
        net = [final[k] - start[k] for k in range(2)]
        result = {"net": net, "showdown": showdown, "hole": hole, "board": board, "winner": winner}
        for ag in agents:
            ag.end_hand(result)
        hand = HandRecord(hand_id=hand_id, source="synthetic", variant="NLHE", players=list(names),
                          stacks=list(start), blinds=[0.5, 1.0], antes=[0.0, 0.0], events=events,
                          hole={0: hole[0], 1: hole[1]}, winnings=[final[k] - stacks[k] + 0.0 for k in range(2)],
                          meta={"net": net, "showdown": showdown, "log": log, "synthetic": True})
        return hand, log


def to_decisions(hand: HandRecord, strength: bool = True):
    """Replay a simulated hand (shared context encoding) and attach truth and hidden state to each decision."""
    res = replay(hand, strength=strength)
    log = hand.meta["log"]
    if len(res.decisions) != len(log):
        raise RuntimeError(f"replay produced {len(res.decisions)} decisions for {len(log)} logged actions")
    for d, entry in zip(res.decisions, log):
        d.truth = entry["probs"]
        d.state = entry["state"]
        if d.action != entry["action"]:
            raise RuntimeError(f"replay mapped action {entry['action']} to {d.action} in hand {hand.hand_id}")
    return res.decisions


def play_match(hero, villain, n_hands: int, seed: int = 0, hero_name: str = "hero", villain_name: str = "villain",
               stacks=(30.0, 60.0, 100.0, 150.0), keep_hands: bool = True):
    """Alternate seats every hand. Decks come from `seed` alone, so two heroes facing the same villain seed see the
    same cards in the same seats (common random numbers for paired comparisons)."""
    table = HeadsUpTable(stacks=stacks, seed=seed)
    deck_rng = np.random.default_rng(seed + 1_000_003)
    hands, nets = [], []
    for k in range(n_hands):
        deck = deck_rng.permutation(52)
        stack = float(deck_rng.choice(stacks))
        if k % 2 == 0:
            agents, names, hero_seat = [hero, villain], [hero_name, villain_name], 0
        else:
            agents, names, hero_seat = [villain, hero], [villain_name, hero_name], 1
        h, _ = table.play_hand(agents, names, f"{seed}-{k}", deck=deck, stack=stack)
        nets.append(h.meta["net"][hero_seat])
        if keep_hands:
            h.meta["hero_seat"] = hero_seat
            hands.append(h)
    return hands, np.array(nets)
