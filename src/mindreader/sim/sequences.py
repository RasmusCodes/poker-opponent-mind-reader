"""Fast synthetic decision sequences with known hidden states, from per-state hand libraries.

1. ``build_libraries``: for each behavioural state, play a stationary opponent in that state against the baseline
   hero on the card-level table and keep every opponent hand: its decisions (situation path, action, true action
   probabilities, strength bucket, showdown flag).
2. ``sample_opponents``: a synthetic opponent is a hidden state path (Markov chain from its spec); hand h is a
   random library hand of state s_h. Hands are coherent (actions follow from real cards and a real policy) and
   the generating state of every decision is known.
3. ``true_tables``: θ_true[s, c] = E[action distribution | state s, situation c], the best any card-blind predictor
   could do if it knew the state: the "oracle" in the experiments.

Within a hand, decisions share the private hand strength, so they are correlated given the state; the HMM treats
them as conditionally independent. That mild misspecification is deliberate: real data has it too.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..bayes.hierarchical import ContextTree, smooth_tree
from ..models.dataset import DecisionSet, group_of
from ..poker.context import FAMILIES, FAMILY_LEGAL, N_GROUPS
from .archetypes import STATE_NAMES
from .opponents import OpponentSpec, make_opponent, transition_matrix
from .table import OpponentAgent, play_match, to_decisions

__all__ = ["HandLibrary", "build_libraries", "sample_opponents", "true_tables"]


@dataclass
class HandLibrary:
    tree: ContextTree
    hands: dict = field(default_factory=dict)      # state name -> list of hands; hand = list of decision tuples

    def save(self, path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"tree": self.tree.to_json(), "hands": self.hands}, f)

    @classmethod
    def load(cls, path) -> "HandLibrary":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(tree=ContextTree.from_json(d["tree"]), hands=d["hands"])


def build_libraries(n_hands: int = 3000, seed: int = 0, states=None) -> HandLibrary:
    from ..decision.strategies import BaselineAgent
    tree = ContextTree.empty(FAMILIES, FAMILY_LEGAL)
    lib = HandLibrary(tree=tree)
    for si, s in enumerate(states or STATE_NAMES):
        opp = OpponentAgent(make_opponent(OpponentSpec(f"lib_{s}", [s]), seed=seed + 101 * si))
        hands, _ = play_match(BaselineAgent(seed=seed + 7 * si), opp, n_hands, seed=seed + 1000 * si)
        out = []
        for h in hands:
            decs = [d for d in to_decisions(h) if d.player == "villain"]
            if not decs:
                continue
            out.append([(tree.add_path(list(d.path)), d.action, d.family, d.legal_bits, d.bucket, d.at_showdown,
                         tuple(d.truth), d.street) for d in decs])
        lib.hands[s] = out
    return lib


def sample_opponents(lib: HandLibrary, specs: list[OpponentSpec], n_hands, seed: int = 0,
                     strength: str = "showdown") -> DecisionSet:
    """Decisions of several synthetic opponents (player index = position in `specs`), ordered by player then hand.

    strength: 'showdown' reveals strength buckets only for hands that reached showdown (as in real hand
    histories), 'all' reveals every bucket (as in the Pluribus logs), 'none' reveals nothing.
    """
    rng = np.random.default_rng(seed)
    n_hands = np.broadcast_to(np.asarray(n_hands), (len(specs),))
    cols = {k: [] for k in ("player", "hand", "leaf", "action", "family", "legal", "bucket", "state", "street")}
    truth = []
    for p, (spec, H) in enumerate(zip(specs, n_hands)):
        A = transition_matrix(spec.states, spec.duration)
        start = np.ones(len(spec.states)) if spec.start is None else np.asarray(spec.start, float)
        s = int(rng.choice(len(spec.states), p=start / start.sum()))
        cum = np.cumsum(A, axis=1)
        for h in range(int(H)):
            if h > 0:
                s = min(int(np.searchsorted(cum[s], rng.random(), side="right")), len(spec.states) - 1)
            name = spec.states[s]
            pool = lib.hands[name]
            hand = pool[int(rng.integers(len(pool)))]
            for (leaf, action, family, legal, bucket, sd, tr, street) in hand:
                cols["player"].append(p)
                cols["hand"].append(h)
                cols["leaf"].append(leaf)
                cols["action"].append(action)
                cols["family"].append(family)
                cols["legal"].append(legal)
                b = bucket if (strength == "all" or (strength == "showdown" and sd)) else -1
                cols["bucket"].append(b)
                cols["state"].append(STATE_NAMES.index(name))
                cols["street"].append(street)
                truth.append(tr)
    arr = {k: np.asarray(v, dtype=np.int64) for k, v in cols.items()}
    return DecisionSet(player=arr["player"], hand=arr["hand"], leaf=arr["leaf"], action=arr["action"],
                       family=arr["family"], legal=arr["legal"], bucket=arr["bucket"], tree=lib.tree,
                       names=[sp.name for sp in specs], street=arr["street"],
                       truth=np.asarray(truth, dtype=float), state=arr["state"])


def true_tables(lib: HandLibrary, kappa: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """(θ_true (S × C × 6), φ_true (S × G × 3)) from the libraries' true action probabilities and strength buckets."""
    C = len(lib.tree)
    S = len(STATE_NAMES)
    sums = np.zeros((S, C, 6))
    sd = np.ones((S, N_GROUPS, 3)) * 0.5
    for name, hands in lib.hands.items():
        k = STATE_NAMES.index(name)
        for hand in hands:
            for (leaf, action, family, legal, bucket, showdown, tr, street) in hand:
                sums[k, leaf] += tr
                g = int(group_of(np.array([family]), np.array([action]))[0])
                if g >= 0 and bucket >= 0:
                    sd[k, g, bucket] += 1
    theta = smooth_tree(sums, lib.tree, kappa=kappa, root_kappa=0.5)
    phi = sd / sd.sum(axis=2, keepdims=True)
    return theta, phi
