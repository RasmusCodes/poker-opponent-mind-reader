"""Hierarchical opponent models: borrowing strength across players and across situations.

Two kinds of hierarchy appear in poker data.

1. Players within a population. A new opponent's c-bet frequency is best guessed from the pool until their own
   sample is large. ``EmpiricalBayesBeta`` fits the pool's Beta prior by maximum marginal likelihood and
   shrinks each player's raw frequency towards it by the weight n / (n + a + b).

2. Situations within situations. "Facing a bet" splits into street, then bet size, then position, board texture
   and stack depth. Fine cells are rare, so their action distributions are smoothed towards their parent cell:

       θ_c = (n_c + κ θ_parent(c)) / (N_c + κ)           (counts n_c include every descendant cell)

   applied top-down from the decision family (whose own prior is uniform over the legal actions). This is the
   posterior mean of Dirichlet(κ θ_parent) after observing n_c: a tree of Dirichlet-Multinomial models in
   which each parent's θ is plugged in as a point estimate (an empirical-Bayes approximation to the fully
   hierarchical model; it under-states uncertainty slightly when the parent itself is poorly estimated).

``PlayerContextModel`` combines both: a player's distribution at a cell is shrunk towards a prior that takes the
population's distribution there and tilts it by the player's own deviation one level up ("deviation
transfer"). A player who folds to flop bets twice as often as the pool is expected to fold to big river bets
more often too, until the river data says otherwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .beta_binomial import Beta, fit_beta_binomial_ml, fit_beta_binomial_moments

__all__ = ["EmpiricalBayesBeta", "ContextTree", "smooth_tree", "PlayerContextModel"]


# ---------------------------------------------------------------------------------------------------------------
# 1. players within a population
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class EmpiricalBayesBeta:
    """Population Beta prior fitted to per-player counts; per-player posteriors and shrinkage."""
    method: str = "ml"           # "ml" (Minka fixed point) or "moments"
    prior: Beta | None = None

    def fit(self, k, n) -> "EmpiricalBayesBeta":
        k = np.asarray(k, dtype=float)
        n = np.asarray(n, dtype=float)
        mm = fit_beta_binomial_moments(k, n)
        if self.method == "moments":
            self.prior = mm
        else:
            init = mm if mm.strength < 1e5 else Beta(mm.mean * 10, (1 - mm.mean) * 10)
            self.prior = fit_beta_binomial_ml(k, n, init=init)
        return self

    def posterior(self, k: float, n: float) -> Beta:
        if self.prior is None:
            raise RuntimeError("fit first")
        return self.prior.update(k, n)

    def posterior_means(self, k, n) -> np.ndarray:
        a, b = self.prior.a, self.prior.b
        return (a + np.asarray(k, float)) / (a + b + np.asarray(n, float))

    def shrinkage(self, n) -> np.ndarray:
        """Weight on the prior mean: (a + b) / (a + b + n)."""
        s = self.prior.a + self.prior.b
        return s / (s + np.asarray(n, float))


# ---------------------------------------------------------------------------------------------------------------
# 2. situations within situations
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class ContextTree:
    """A forest of context cells. Roots are decision families; every other cell has exactly one parent.

    keys[i] is the cell's path joined by '|', e.g. 'POST_FACING|flop|medium|IP|hu|wet|deep'. Arrays are
    indexed by cell id. ``legal[f]`` is the action mask of family f (shared by every cell of that family).
    """
    keys: list = field(default_factory=list)
    parent: list = field(default_factory=list)
    level: list = field(default_factory=list)
    family: list = field(default_factory=list)
    family_names: list = field(default_factory=list)
    legal: np.ndarray | None = None
    _index: dict = field(default_factory=dict, repr=False)

    @classmethod
    def empty(cls, family_names, legal_masks) -> "ContextTree":
        t = cls(family_names=list(family_names), legal=np.asarray(legal_masks, dtype=bool))
        for f, name in enumerate(family_names):
            t._add(name, -1, 0, f)
        return t

    def _add(self, key, parent, level, family) -> int:
        idx = len(self.keys)
        self.keys.append(key)
        self.parent.append(parent)
        self.level.append(level)
        self.family.append(family)
        self._index[key] = idx
        return idx

    def add_path(self, path) -> int:
        """Insert a path (family name, refinement 1, refinement 2, ...) and return the leaf cell id."""
        fam = self.family_names.index(path[0])
        node = fam
        key = path[0]
        for depth, part in enumerate(path[1:], start=1):
            key = key + "|" + str(part)
            nxt = self._index.get(key)
            if nxt is None:
                nxt = self._add(key, node, depth, fam)
            node = nxt
        return node

    def index(self, key: str) -> int:
        return self._index[key]

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def n_levels(self) -> int:
        return int(max(self.level)) + 1

    def arrays(self):
        return (np.asarray(self.parent, dtype=np.int64), np.asarray(self.level, dtype=np.int64),
                np.asarray(self.family, dtype=np.int64))

    def path_of(self, cell: int) -> list[int]:
        out = [cell]
        while self.parent[out[-1]] >= 0:
            out.append(self.parent[out[-1]])
        return out[::-1]

    def paths_matrix(self) -> np.ndarray:
        """(n_cells × n_levels) ancestor ids, padded with −1 beyond each cell's own level."""
        L = self.n_levels
        out = -np.ones((len(self), L), dtype=np.int64)
        for c in range(len(self)):
            p = self.path_of(c)
            out[c, : len(p)] = p
        return out

    def to_json(self) -> dict:
        return {"keys": self.keys, "parent": list(map(int, self.parent)), "level": list(map(int, self.level)),
                "family": list(map(int, self.family)), "family_names": self.family_names,
                "legal": self.legal.astype(int).tolist()}

    @classmethod
    def from_json(cls, d) -> "ContextTree":
        t = cls(keys=list(d["keys"]), parent=list(d["parent"]), level=list(d["level"]), family=list(d["family"]),
                family_names=list(d["family_names"]), legal=np.asarray(d["legal"], dtype=bool))
        t._index = {k: i for i, k in enumerate(t.keys)}
        return t

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f)


def aggregate_counts(counts: np.ndarray, tree: ContextTree) -> np.ndarray:
    """Add every cell's counts into all of its ancestors. Works on (..., C, A) arrays."""
    parent, level, _ = tree.arrays()
    total = np.array(counts, dtype=float, copy=True)
    flat = total.reshape(-1, total.shape[-2], total.shape[-1])   # a view: (K', C, A)
    for lev in range(int(level.max()), 0, -1):
        cells = np.flatnonzero(level == lev)
        if len(cells) == 0:
            continue
        for k in range(flat.shape[0]):
            np.add.at(flat[k], parent[cells], flat[k][cells])   # add.at accumulates repeated parents
    return total


def smooth_tree(counts: np.ndarray, tree: ContextTree, kappa=10.0, root_kappa: float | None = None,
                base: np.ndarray | None = None, aggregated: bool = False) -> np.ndarray:
    """Hierarchical Dirichlet smoothing over the context tree.

    counts: (C, A) or (K, C, A) action counts per cell (direct counts; aggregated=True if they already include
    descendants). kappa: scalar or per-level array of concentrations. base: (F, A) prior mean for each family
    root (default: uniform over the family's legal actions). Returns θ with the same shape; illegal actions get 0.
    """
    parent, level, family = tree.arrays()
    legal = tree.legal
    total = counts if aggregated else aggregate_counts(counts, tree)
    total = np.asarray(total, dtype=float)
    kap = np.broadcast_to(np.asarray(kappa, dtype=float), (int(level.max()) + 1,)) if np.ndim(kappa) else \
        np.full(int(level.max()) + 1, float(kappa))
    rk = kap[0] if root_kappa is None else root_kappa
    if base is None:
        base = legal / legal.sum(axis=1, keepdims=True)
    theta = np.zeros_like(total)
    roots = np.flatnonzero(level == 0)
    mask_r = legal[family[roots]]
    num = total[..., roots, :] + rk * base[family[roots]]
    theta[..., roots, :] = np.where(mask_r, num, 0.0) / np.sum(np.where(mask_r, num, 0.0), axis=-1, keepdims=True)
    for lev in range(1, int(level.max()) + 1):
        cells = np.flatnonzero(level == lev)
        if len(cells) == 0:
            continue
        m = legal[family[cells]]
        num = total[..., cells, :] + kap[lev] * theta[..., parent[cells], :]
        num = np.where(m, num, 0.0)
        theta[..., cells, :] = num / np.sum(num, axis=-1, keepdims=True)
    return theta


class PlayerContextModel:
    """Online per-player action model with hierarchical shrinkage and optional exponential forgetting.

    Population tables θ_pop (C × A) come from ``smooth_tree`` on training data. For a player p at leaf c with
    ancestor path c_0 (family) → ... → c_L = c:

        θ_p(c_0) = (n_p(c_0) + κ θ_pop(c_0)) / (N_p(c_0) + κ)
        θ_p(c_l) = (n_p(c_l) + κ m_p(c_l)) / (N_p(c_l) + κ),   m_p(c_l) ∝ θ_pop(c_l) · θ_p(c_{l−1}) / θ_pop(c_{l−1})

    n_p(c) counts the player's actions in c and all its descendants. With forgetting λ < 1 every count decays by
    λ per hand the player plays, so the effective memory is about 1/(1 − λ) hands.

    ``transfer`` = ρ is the exponent on the deviation ratio (0 = plain shrinkage to the population cell, 1 = full
    multiplicative transfer; ratios are capped to [0.2, 5]). Measured on simulated players, full transfer with a
    weak prior (κ = 2) over-fits badly (log-loss 0.909 vs 0.801 without), so the default is ρ = 0; RQ4 reports it.
    """

    def __init__(self, tree: ContextTree, theta_pop: np.ndarray, kappa: float = 8.0, forgetting: float = 1.0,
                 transfer: float = 0.0):
        self.tree = tree
        self.theta_pop = np.asarray(theta_pop, dtype=float)
        self.kappa = float(kappa)
        self.lam = float(forgetting)
        self.transfer = float(transfer)
        self.paths = [tree.path_of(c) for c in range(len(tree))]
        self.legal = tree.legal[np.asarray(tree.family)]
        self.counts: dict = {}     # player -> {cell: np.ndarray(A)}
        self.stamp: dict = {}      # player -> {cell: hand index of last decay}
        self.hand_no: dict = {}    # player -> current hand index

    def reset(self):
        self.counts.clear(); self.stamp.clear(); self.hand_no.clear()

    def start_hand(self, player) -> None:
        self.hand_no[player] = self.hand_no.get(player, -1) + 1

    def _cell_counts(self, player, cell) -> np.ndarray:
        pc = self.counts.setdefault(player, {})
        v = pc.get(cell)
        if v is None:
            v = np.zeros(self.theta_pop.shape[1])
            pc[cell] = v
            self.stamp.setdefault(player, {})[cell] = self.hand_no.get(player, 0)
            return v
        if self.lam < 1.0:
            st = self.stamp[player]
            h = self.hand_no.get(player, 0)
            gap = h - st[cell]
            if gap > 0:
                v *= self.lam ** gap
                st[cell] = h
        return v

    def predict(self, player, leaf: int) -> np.ndarray:
        path = self.paths[leaf]
        prev = None
        for depth, c in enumerate(path):
            n = self._cell_counts(player, c)
            pop = self.theta_pop[c]
            if depth == 0 or self.transfer <= 0:
                prior = pop
            else:
                ratio = np.divide(prev, self.theta_pop[path[depth - 1]], out=np.ones_like(prev),
                                  where=self.theta_pop[path[depth - 1]] > 0)
                prior = pop * np.clip(ratio, 0.2, 5.0) ** self.transfer
                s = prior.sum()
                prior = prior / s if s > 0 else pop
            th = (n + self.kappa * prior)
            th = np.where(self.legal[c], th, 0.0)
            prev = th / th.sum()
        return prev

    def observe(self, player, leaf: int, action: int, weight: float = 1.0) -> None:
        for c in self.paths[leaf]:
            self._cell_counts(player, c)[action] += weight

    def credible_interval(self, player, cell: int, action: int, level: float = 0.9) -> tuple[float, float, float]:
        """Posterior mean and equal-tailed interval of P(action | cell) for one player (Beta marginal)."""
        th = self.predict(player, cell)
        n = self._cell_counts(player, cell)
        strength = self.kappa + float(n.sum())
        b = Beta(max(th[action] * strength, 1e-9), max((1 - th[action]) * strength, 1e-9))
        lo, hi = b.interval(level)
        return float(th[action]), lo, hi
