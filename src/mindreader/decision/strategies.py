"""A simplified decision engine: an opponent-agnostic baseline and exploitative adjustments driven by a model.

This is deliberately *not* a solver (the sibling project poker-ecosystem computes equilibria). It is a transparent
heuristic engine whose only difference between variants is where its beliefs about the opponent come from, so the
experiments measure the value of the opponent model and nothing else.

Baseline (no opponent information): thresholds on the hand percentile h and the price of a call.
    open the small blind with h ≥ 0.30; defend the big blind against an open with h ≥ 0.40, re-raise h ≥ 0.88;
    postflop bet for value with h ≥ 0.75 (large with h ≥ 0.90), bluff weak hands (h < 0.25) 30% of the time
    (45% with the initiative); call a bet with h ≥ 0.25 + 1.2·price, raise with h ≥ 0.92.

Exploit (same skeleton, beliefs from a predictor):
    bet / check: one-step expected values, using the predicted fold probability f(b) for each size b and the
    strength of the hands that continue (top 1 − f of a uniform range):
        EV(bet b) = f·P + (1 − f)·(e·(P + 2b) − b),   e = clip((h − f)/(1 − f), 0, 1),   EV(check) = h·P
    call / fold against a bet: equity against the predicted composition of the betting range (shares of weak /
    medium / strong hands from the strength model):  call iff e·(pot + b) − b > 0
    preflop: open / defend thresholds move with the predicted fold-to-open and opening frequencies.
A `margin` (in pots) keeps the baseline action unless the model's preferred action is better by at least that much.

Predictors: PopulationPredictor (pool tendencies only), StaticPredictor (hierarchical Dirichlet per player),
HMMPredictor (filtered hidden state of the contextual HMM), OraclePredictor (the true hidden state and tables).
"""
from __future__ import annotations

import numpy as np

from ..bayes.hierarchical import PlayerContextModel
from ..poker.context import (BET_LARGE, BET_SMALL, CALL, CHECK, FOLD, POST_FACING, POST_UNOPENED, PRE_FACING_RAISE,
                             PRE_OPTION, PRE_UNRAISED, RAISE, STREETS, board_texture, depth_bucket_bb, price_bucket,
                             spr_bucket)

__all__ = ["BaselineAgent", "ExploitAgent", "PopulationPredictor", "StaticPredictor", "HMMPredictor",
           "OraclePredictor", "villain_path", "leaf_for"]

AGGR_GROUP = 2   # 'post_aggressive' in context.GROUP_NAMES


def leaf_for(tree, path) -> int:
    """Deepest existing cell along a path (back off when the exact situation was never seen in training)."""
    key = path[0]
    node = tree.index(key)
    for part in path[1:]:
        key = key + "|" + part
        nxt = tree._index.get(key)
        if nxt is None:
            break
        node = nxt
    return node


def villain_path(family: int, street: int, villain_seat: int, pot: float, to_call: float, eff: float,
                 board, pressure: str | None = None) -> tuple:
    """Context path of the opponent's next decision, encoded exactly as ``replay`` would (heads-up)."""
    from ..poker.context import FAMILIES
    if street == 0:
        pos = "BTN" if villain_seat == 0 else "BB"
        depth = depth_bucket_bb(eff)
        tex = "-"
    else:
        pos = "IP" if villain_seat == 0 else "OOP"
        depth = spr_bucket(eff, pot)
        tex = board_texture(board)
    if pressure is None:
        pressure = ("bet_" + price_bucket(to_call, pot)) if family == POST_FACING else "no_initiative"
    return (FAMILIES[family], STREETS[street], pressure, f"{pos}/hu", f"{tex}/{depth}")


# ------------------------------------------------------------------------------------------------ predictors
class PopulationPredictor:
    name = "population"

    def __init__(self, tree, theta_pop, phi_pop):
        self.tree, self.theta_pop, self.phi_pop = tree, np.asarray(theta_pop), np.asarray(phi_pop)

    def reset(self):
        pass

    def start_hand(self):
        pass

    def action_probs(self, path) -> np.ndarray:
        return self.theta_pop[leaf_for(self.tree, path)]

    def strength_shares(self) -> np.ndarray:
        return self.phi_pop[AGGR_GROUP]

    def observe(self, path, action):
        pass

    def end_hand(self, decisions):
        pass


class StaticPredictor(PopulationPredictor):
    """Per-opponent hierarchical Dirichlet over situations + Dirichlet over showdown strength of their bets."""
    name = "static"

    def __init__(self, tree, theta_pop, phi_pop, kappa: float = 8.0, forgetting: float = 1.0, strength_kappa=10.0):
        super().__init__(tree, theta_pop, phi_pop)
        self.kappa, self.forgetting, self.strength_kappa = kappa, forgetting, strength_kappa
        self.reset()

    def reset(self):
        self.m = PlayerContextModel(self.tree, self.theta_pop, kappa=self.kappa, forgetting=self.forgetting)
        self.sd_counts = np.zeros(3)

    def start_hand(self):
        self.m.start_hand("v")

    def action_probs(self, path) -> np.ndarray:
        return self.m.predict("v", leaf_for(self.tree, path))

    def strength_shares(self) -> np.ndarray:
        return (self.sd_counts + self.strength_kappa * self.phi_pop[AGGR_GROUP]) / (self.sd_counts.sum() + self.strength_kappa)

    def observe(self, path, action):
        self.m.observe("v", leaf_for(self.tree, path), int(action))

    def end_hand(self, decisions):
        for fam, act, bucket in decisions:
            if bucket >= 0 and fam == POST_UNOPENED and act in (BET_SMALL, BET_LARGE) or (
                    bucket >= 0 and fam == POST_FACING and act == RAISE):
                self.sd_counts[bucket] += 1


class HMMPredictor(PopulationPredictor):
    """Online belief over the contextual HMM's states; predictions are belief-weighted state tables."""
    name = "hmm"

    def __init__(self, hmm):
        super().__init__(hmm.tree, hmm.theta_pop, hmm.phi_pop)
        self.hmm = hmm
        self.reset()

    def reset(self):
        self.belief = self.hmm.pi.copy()
        self.post = self.belief.copy()

    def start_hand(self):
        self.post = self.belief.copy()

    def action_probs(self, path) -> np.ndarray:
        return self.post @ self.hmm.theta[:, leaf_for(self.tree, path), :]

    def strength_shares(self) -> np.ndarray:
        return self.post @ self.hmm.phi[:, AGGR_GROUP, :]

    def observe(self, path, action):
        lik = self.hmm.theta[:, leaf_for(self.tree, path), int(action)]
        p = self.post * lik
        self.post = p / p.sum() if p.sum() > 0 else self.post

    def end_hand(self, decisions):
        from ..poker.context import action_group
        p = self.post
        if self.hmm.use_strength:
            for fam, act, bucket in decisions:
                g = action_group(fam, act)
                if bucket >= 0 and g >= 0:
                    p = p * self.hmm.phi[:, g, bucket]
                    p = p / p.sum()
        self.belief = p @ self.hmm.A


class OraclePredictor(PopulationPredictor):
    """Knows the opponent's true hidden state at every decision and the true per-state tables."""
    name = "oracle"

    def __init__(self, tree, theta_true, phi_true, theta_pop, phi_pop, opponent):
        super().__init__(tree, theta_pop, phi_pop)
        self.theta_true, self.phi_true, self.opp = np.asarray(theta_true), np.asarray(phi_true), opponent

    def action_probs(self, path) -> np.ndarray:
        return self.theta_true[self.opp.hidden_state, leaf_for(self.tree, path)]

    def strength_shares(self) -> np.ndarray:
        return self.phi_true[self.opp.hidden_state, AGGR_GROUP]


# ------------------------------------------------------------------------------------------------ agents
class BaselineAgent:
    name = "baseline"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.seat = None

    def new_hand(self, seat, info):
        self.seat = seat

    def observe(self, seat, obs, action):
        pass

    def end_hand(self, result):
        pass

    def baseline_probs(self, obs) -> np.ndarray:
        h, fam, legal = obs["h"], obs["family"], obs["legal"]
        p = np.zeros(6)
        if fam == PRE_UNRAISED:
            p[RAISE if h >= 0.30 else FOLD] = 1
        elif fam == PRE_OPTION:
            p[RAISE if h >= 0.80 else CHECK] = 1
        elif fam == PRE_FACING_RAISE:
            thr_call = 0.40 if obs["raises"] <= 1 else (0.70 if obs["raises"] == 2 else 0.85)
            thr_raise = 0.88 if obs["raises"] <= 1 else 0.95
            p[RAISE if h >= thr_raise else (CALL if h >= thr_call else FOLD)] = 1
        elif fam == POST_UNOPENED:
            if h >= 0.75:
                p[BET_LARGE if h >= 0.90 else BET_SMALL] = 1
            elif h < 0.25:
                q = 0.45 if obs["initiative"] else 0.30
                p[BET_SMALL], p[CHECK] = q, 1 - q
            else:
                p[CHECK] = 1
        elif fam == POST_FACING:
            if h >= 0.92:
                p[RAISE] = 1
            elif h >= 0.25 + 1.2 * obs["price"]:
                p[CALL] = 1
            else:
                p[FOLD] = 1
        p = p * legal
        if p.sum() <= 0:          # e.g. raise not allowed: fall back to calling / checking
            p[CALL if legal[CALL] else CHECK] = 1
        return p / p.sum()

    def decide(self, obs):
        p = self.baseline_probs(obs)
        return int(self.rng.choice(6, p=p)), p


class ExploitAgent(BaselineAgent):
    def __init__(self, predictor, margin: float = 0.0, seed: int = 0, name: str | None = None):
        super().__init__(seed)
        self.pred = predictor
        self.margin = margin
        self.name = name or f"exploit_{predictor.name}" + (f"_m{margin:g}" if margin else "")
        self.villain_decisions = []
        self.pop_fold_open = None

    # bookkeeping of the opponent's actions -------------------------------------------------------------
    def new_hand(self, seat, info):
        self.seat = seat
        self.pred.start_hand()
        self.villain_decisions = []
        self._street_aggr = {}

    def observe(self, seat, obs, action):
        if seat == self.seat:
            return
        eff = min(obs["stack"] + obs.get("street_c", 0.0), obs["opp_stack"] + obs.get("opp_street_c", 0.0))
        path = villain_path(obs["family"], obs["street"], seat, obs["pot"], obs["to_call"], eff, obs["board"],
                            pressure=self._pressure(obs, seat))
        self.pred.observe(path, action)
        self.villain_decisions.append((obs["family"], action, obs["street"]))

    def _pressure(self, obs, seat):
        fam = obs["family"]
        if fam == PRE_UNRAISED:
            return "first_in" if obs.get("limpers", 0) == 0 else "limped"
        if fam == PRE_OPTION:
            return "option"
        if fam == PRE_FACING_RAISE:
            return "vs_open" if obs["raises"] == 1 else ("vs_3bet" if obs["raises"] == 2 else "vs_4bet+")
        if fam == POST_UNOPENED:
            return "initiative" if obs["initiative"] else ("no_initiative" if obs["street"] > 0 else "no_aggr")
        return ("bet_" if obs["raises"] <= 1 else "raise_") + price_bucket(obs["to_call"], obs["pot"])

    def end_hand(self, result):
        from ..poker.context import strength_bucket
        from ..poker.evaluator import percentile_vs_random
        from ..poker.replay import preflop_percentile
        decs = []
        if result.get("showdown"):
            vs = 1 - self.seat
            hole, board = result["hole"][vs], result["board"]
            for fam, act, street in self.villain_decisions:
                b = board[:0] if street == 0 else board[: 2 + street]
                pct = preflop_percentile(*hole) if street == 0 else percentile_vs_random(hole, b)
                decs.append((fam, act, strength_bucket(pct)))
        else:
            decs = [(fam, act, -1) for fam, act, _ in self.villain_decisions]
        self.pred.end_hand(decs)

    # decisions -----------------------------------------------------------------------------------------
    def decide(self, obs):
        base = self.baseline_probs(obs)
        fam, h, legal = obs["family"], obs["h"], obs["legal"]
        vs = 1 - obs["seat"]
        eff = min(obs["stack"] + obs.get("street_c", 0.0), obs["opp_stack"] + obs.get("opp_street_c", 0.0))
        if fam == POST_UNOPENED:
            P = obs["pot"]
            evs = {CHECK: h * P}
            for a, frac in ((BET_SMALL, 1 / 3), (BET_LARGE, 0.75)):
                if not legal[a]:
                    continue
                b = min(frac * P, obs["stack"])
                pr = self.pred.action_probs(villain_path(POST_FACING, obs["street"], vs, P + b, b, eff, obs["board"]))
                f = float(pr[FOLD])
                e = float(np.clip((h - f) / max(1 - f, 1e-9), 0, 1))
                evs[a] = f * P + (1 - f) * (e * (P + 2 * b) - b)
            return self._choose(evs, base, P)
        if fam == POST_FACING:
            if h >= 0.92 and legal[RAISE]:
                return RAISE, base
            sh = self.pred.strength_shares()
            beat = np.array([min(1.0, h / 0.45), float(np.clip((h - 0.45) / 0.35, 0, 1)),
                             float(np.clip((h - 0.80) / 0.20, 0, 1))])
            e = float(sh @ beat)
            evs = {FOLD: 0.0, CALL: e * (obs["pot"] + obs["to_call"]) - obs["to_call"]}
            return self._choose(evs, base, obs["pot"])
        if fam in (PRE_UNRAISED, PRE_FACING_RAISE):
            h0 = h
            if fam == PRE_UNRAISED:
                pr = self.pred.action_probs(villain_path(PRE_FACING_RAISE, 0, vs, 3.5, 1.5, eff, [], "vs_open"))
                pop = self.pred.theta_pop[leaf_for(self.pred.tree, villain_path(PRE_FACING_RAISE, 0, vs, 3.5, 1.5, eff,
                                                                                [], "vs_open"))]
                shift = 0.8 * (pr[FOLD] - pop[FOLD])         # steal wider against an over-folder
                h0 = h + shift
            elif obs["raises"] == 1:
                pr = self.pred.action_probs(villain_path(PRE_UNRAISED, 0, vs, 1.5, 0.5, eff, [], "first_in"))
                pop = self.pred.theta_pop[leaf_for(self.pred.tree, villain_path(PRE_UNRAISED, 0, vs, 1.5, 0.5, eff,
                                                                                [], "first_in"))]
                h0 = h + 0.5 * (pr[RAISE] - pop[RAISE])     # defend wider against a wide opener
            p = self.baseline_probs({**obs, "h": float(np.clip(h0, 0, 1))})
            return int(self.rng.choice(6, p=p)), p
        return int(self.rng.choice(6, p=base)), base

    def _choose(self, evs: dict, base: np.ndarray, pot: float):
        best = max(evs, key=evs.get)
        base_a = int(np.argmax(base)) if base.max() == 1 else None
        if base_a is not None and base_a in evs and evs[best] - evs[base_a] < self.margin * pot:
            best = base_a
        p = np.zeros(6)
        p[best] = 1.0
        return int(best), p
