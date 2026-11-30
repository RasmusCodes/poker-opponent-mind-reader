"""Synthetic opponents whose behavioural state follows a hidden Markov chain (plus optional tilt).

State dynamics (between hands):
    with probability 1 − 1/duration stay in the current state; otherwise move according to the jump matrix;
    tilt: after losing at least ``tilt_bb`` big blinds in a hand, jump to a tilt state with probability ``tilt_prob``.

Presets (``PROFILES``) cover stationary players of each archetype, slow and fast switchers, a tilter and an
adaptive exploiter. ``make_opponent`` builds one from a spec dict, ``random_population`` draws many.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .archetypes import ARCHETYPES, STATE_NAMES, HeroStats, action_probs

__all__ = ["OpponentSpec", "LatentOpponent", "PROFILES", "make_opponent", "random_population", "transition_matrix"]


def transition_matrix(states: list[str], duration: float, jump: np.ndarray | None = None) -> np.ndarray:
    K = len(states)
    if K == 1 or not np.isfinite(duration):
        return np.eye(K)
    stay = 1 - 1 / duration
    J = np.ones((K, K)) - np.eye(K) if jump is None else np.asarray(jump, float).copy()
    np.fill_diagonal(J, 0)
    J = J / J.sum(axis=1, keepdims=True)
    return stay * np.eye(K) + (1 - stay) * J


@dataclass
class OpponentSpec:
    name: str
    states: list
    duration: float = float("inf")         # mean hands per regime
    start: list | None = None             # initial distribution over `states`
    tilt_states: list = field(default_factory=list)
    tilt_bb: float = 40.0
    tilt_prob: float = 0.0
    tilt_duration: float = 30.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["duration"] = None if not np.isfinite(self.duration) else self.duration
        return d


PROFILES: dict[str, OpponentSpec] = {
    **{f"stationary_{s}": OpponentSpec(f"stationary_{s}", [s]) for s in STATE_NAMES if s != "exploitative"},
    "slow_switcher": OpponentSpec("slow_switcher", ["tight", "aggressive", "loose"], duration=300.0),
    "fast_switcher": OpponentSpec("fast_switcher", ["tight", "aggressive", "loose", "passive"], duration=40.0),
    "bluff_value_switcher": OpponentSpec("bluff_value_switcher", ["bluff_heavy", "value_heavy"], duration=150.0),
    "tilter": OpponentSpec("tilter", ["tight", "aggressive", "unpredictable"], duration=float("inf"), start=[1, 0, 0],
                           tilt_states=["aggressive", "unpredictable"], tilt_bb=30.0, tilt_prob=0.8, tilt_duration=25.0),
    "chameleon": OpponentSpec("chameleon", [s for s in STATE_NAMES if s != "exploitative"], duration=60.0),
    "exploiter": OpponentSpec("exploiter", ["exploitative"]),
}


class LatentOpponent:
    """A synthetic player: a hidden state chain over archetypes and the archetype policy."""

    def __init__(self, spec: OpponentSpec, seed: int = 0):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self.states = list(spec.states)
        self.A = transition_matrix(self.states, spec.duration)
        start = np.ones(len(self.states)) if spec.start is None else np.asarray(spec.start, float)
        self.start = start / start.sum()
        self.state = int(self.rng.choice(len(self.states), p=self.start))
        self.tilt_left = 0
        self.base_state = self.state
        self.hero = HeroStats()
        self.hands = 0

    @property
    def state_name(self) -> str:
        return self.states[self.state]

    @property
    def global_state(self) -> int:
        """Index of the current state in STATE_NAMES (common labels across opponents)."""
        return STATE_NAMES.index(self.state_name)

    def new_hand(self, last_net: float | None = None) -> None:
        sp = self.spec
        if self.hands > 0:
            if self.tilt_left > 0:
                self.tilt_left -= 1
                if self.tilt_left == 0:
                    self.state = self.base_state
            elif sp.tilt_prob > 0 and last_net is not None and last_net <= -sp.tilt_bb and self.rng.random() < sp.tilt_prob:
                self.base_state = self.state
                self.state = self.states.index(sp.tilt_states[self.rng.integers(len(sp.tilt_states))])
                self.tilt_left = max(1, int(self.rng.geometric(1 / sp.tilt_duration)))
            else:
                self.state = int(self.rng.choice(len(self.states), p=self.A[self.state]))
        self.hands += 1

    def probs(self, obs: dict) -> np.ndarray:
        style = ARCHETYPES[self.state_name]
        return action_probs(style, obs["family"], obs["h"], obs.get("price", 0.25), obs.get("initiative", False),
                            obs["legal"], self.hero)

    def decide(self, obs: dict) -> tuple[int, np.ndarray]:
        p = self.probs(obs)
        a = int(self.rng.choice(6, p=p))
        return a, p

    def observe_opponent(self, family: int, action: int) -> None:
        self.hero.observe(family, action)


def make_opponent(spec: OpponentSpec | dict | str, seed: int = 0) -> LatentOpponent:
    if isinstance(spec, str):
        spec = PROFILES[spec]
    elif isinstance(spec, dict):
        spec = OpponentSpec(**spec)
    return LatentOpponent(spec, seed=seed)


def random_population(n: int, seed: int = 0, durations=(40.0, 150.0, 600.0, float("inf"))) -> list[OpponentSpec]:
    """n opponents, each with 1-3 random states (no exploitative) and a random regime duration."""
    rng = np.random.default_rng(seed)
    pool = [s for s in STATE_NAMES if s != "exploitative"]
    out = []
    for i in range(n):
        k = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        st = list(rng.choice(pool, size=k, replace=False))
        dur = float(rng.choice(durations)) if k > 1 else float("inf")
        out.append(OpponentSpec(f"pop{i:04d}", st, duration=dur))
    return out
