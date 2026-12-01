"""Predictive opponent models, all evaluated the same way: decision by decision, causally.

For every decision d (in each player's chronological order) a model outputs P(a_d | situation c_d, everything the
model was allowed to see before d). Parameters are fitted on the training period only; within the evaluation
periods the models keep updating online from the actions they have already seen, as a player would at the table.

Models
------
population      θ_pop[c]: the pool's action distribution in this situation (no player information)
frequency       a HUD: the player's own raw frequencies at a coarse level (family × street), add-one smoothed
leaf_frequency  raw frequencies at the finest situation, add-one smoothed (deliberately over-fitting)
static          hierarchical Dirichlet: player shrunk to population + context backoff with deviation transfer
forgetting      the static model with counts decaying by λ per hand (adaptive statistics)
mixture         contextual HMM without switching: each player is one latent type for the whole sample
hmm             contextual HMM: latent states that persist but can switch between hands
logistic        multinomial logistic regression on situation features + the player's running statistics
"""
from __future__ import annotations

import numpy as np

from ..bayes.hierarchical import PlayerContextModel, smooth_tree
from ..hmm.contextual import ContextualHMM
from .dataset import DecisionSet

__all__ = ["PopulationModel", "FrequencyModel", "StaticModel", "HMMModel", "LogisticModel", "renormalise"]


def renormalise(pred: np.ndarray, legal: np.ndarray) -> np.ndarray:
    p = pred * legal
    z = p.sum(axis=1, keepdims=True)
    bad = z[:, 0] <= 0
    p[bad] = legal[bad]
    z[bad] = legal[bad].sum(axis=1, keepdims=True)
    return p / z


class PopulationModel:
    name = "population"

    def __init__(self, kappa: float = 8.0):
        self.kappa = kappa
        self.theta = None

    def fit(self, train: DecisionSet) -> "PopulationModel":
        C, A = len(train.tree), 6
        counts = np.bincount(train.leaf * A + train.action, minlength=C * A).reshape(C, A).astype(float)
        self.theta = smooth_tree(counts, train.tree, kappa=self.kappa, root_kappa=1.0)
        return self

    def predict_all(self, ds: DecisionSet) -> np.ndarray:
        return renormalise(self.theta[ds.leaf], ds.legal_matrix())


class FrequencyModel:
    """Online raw frequencies per player at a fixed tree level, with `alpha` pseudo-counts spread uniformly."""

    def __init__(self, level: int = 1, alpha: float = 1.0, name: str | None = None):
        self.level = level
        self.alpha = alpha
        self.name = name or ("frequency" if level <= 1 else "leaf_frequency")

    def fit(self, train: DecisionSet) -> "FrequencyModel":
        return self

    def predict_all(self, ds: DecisionSet) -> np.ndarray:
        paths = ds.tree.paths_matrix()
        lev = np.minimum(self.level, np.asarray(ds.tree.level)[ds.leaf])
        cell = paths[ds.leaf, lev]
        legal_fam = ds.tree.legal[np.asarray(ds.tree.family)[cell]].astype(float)
        # cumulative counts of (player, cell, action) strictly before each decision
        key = ds.player.astype(np.int64) * len(ds.tree) + cell
        out = np.zeros((len(ds), 6))
        order = np.lexsort((np.arange(len(ds)), key))       # stable within key, chronological
        k_sorted = key[order]
        a_sorted = ds.action[order]
        onehot = np.zeros((len(ds), 6))
        onehot[np.arange(len(ds)), a_sorted] = 1.0
        csum = np.cumsum(onehot, axis=0)
        start = np.ones(len(ds), dtype=bool)
        start[1:] = k_sorted[1:] != k_sorted[:-1]
        grp_first = np.maximum.accumulate(np.where(start, np.arange(len(ds)), 0))
        before = csum - onehot - (csum[grp_first] - onehot[grp_first])
        out[order] = before
        prior = legal_fam * (self.alpha / legal_fam.sum(axis=1, keepdims=True))
        return renormalise(out + prior, ds.legal_matrix())


class StaticModel:
    """Hierarchical Dirichlet per player (``PlayerContextModel``); forgetting < 1 gives the adaptive version."""

    def __init__(self, kappa: float = 8.0, pop_kappa: float = 8.0, forgetting: float = 1.0, transfer: float = 0.0,
                 name: str | None = None):
        self.kappa = kappa
        self.pop_kappa = pop_kappa
        self.forgetting = forgetting
        self.transfer = transfer
        self.name = name or ("static" if forgetting >= 1 else f"forgetting_{forgetting:g}")
        self.theta_pop = None

    def fit(self, train: DecisionSet) -> "StaticModel":
        self.theta_pop = PopulationModel(self.pop_kappa).fit(train).theta
        return self

    def predict_all(self, ds: DecisionSet, return_strength: bool = False) -> np.ndarray:
        m = PlayerContextModel(ds.tree, self.theta_pop, kappa=self.kappa, forgetting=self.forgetting,
                               transfer=self.transfer)
        lm = ds.legal_matrix()
        out = np.zeros((len(ds), 6))
        step_of = ds.steps()[0]
        prev_step = -1
        names = ds.player
        for d in range(len(ds)):
            p = names[d]
            if step_of[d] != prev_step:
                m.start_hand(p)
                prev_step = step_of[d]
            out[d] = m.predict(p, int(ds.leaf[d]))
            m.observe(p, int(ds.leaf[d]), int(ds.action[d]))
        return renormalise(out, lm)


class HMMModel:
    def __init__(self, n_states: int = 4, switching: bool = True, name: str | None = None, fit_kwargs=None,
                 **hmm_kwargs):
        self.n_states = n_states
        self.switching = switching
        self.hmm_kwargs = hmm_kwargs
        self.fit_kwargs = fit_kwargs or {}
        self.name = name or (f"hmm_{n_states}" if switching else f"mixture_{n_states}")
        self.hmm: ContextualHMM | None = None

    def fit(self, train: DecisionSet) -> "HMMModel":
        self.hmm = ContextualHMM(self.n_states, train.tree, switching=self.switching, **self.hmm_kwargs)
        self.hmm.fit(train, **self.fit_kwargs)
        return self

    def predict_all(self, ds: DecisionSet) -> np.ndarray:
        return self.hmm.filter(ds)["pred"]


class LogisticModel:
    """Discriminative baseline: multinomial logistic regression on situation one-hots (tree levels 1-4) and the
    player's running family-level action frequencies (computed causally, shrunk to the population)."""
    name = "logistic"

    def __init__(self, C: float = 1.0, max_rows: int = 400_000, seed: int = 0):
        self.C = C
        self.max_rows = max_rows
        self.seed = seed
        self.clf = None
        self.vocab = None

    def _features(self, ds: DecisionSet):
        from scipy import sparse
        paths = ds.tree.paths_matrix()[ds.leaf]                 # (D, L)
        L = paths.shape[1]
        cols = []
        for lev in range(1, L):
            cols.append(np.where(paths[:, lev] >= 0, paths[:, lev], paths[:, 0]))
        cat = np.stack(cols, axis=1)
        if self.vocab is None:
            self.vocab = {int(v): i for i, v in enumerate(np.unique(cat))}
        idx = np.vectorize(lambda v: self.vocab.get(int(v), -1))(cat)
        rows = np.repeat(np.arange(len(ds)), cat.shape[1])
        ok = idx.ravel() >= 0
        X1 = sparse.csr_matrix((np.ones(ok.sum()), (rows[ok], idx.ravel()[ok])), shape=(len(ds), len(self.vocab)))
        run = FrequencyModel(level=0, alpha=4.0).predict_all(ds)     # running family-level frequencies
        fam = np.zeros((len(ds), 5 * 6))
        for f in range(5):
            sel = ds.family == f
            fam[sel, f * 6:(f + 1) * 6] = np.log(np.maximum(run[sel], 1e-4))
        return sparse.hstack([X1, sparse.csr_matrix(fam)]).tocsr()

    def fit(self, train: DecisionSet) -> "LogisticModel":
        from sklearn.linear_model import LogisticRegression
        X = self._features(train)
        y = train.action
        if X.shape[0] > self.max_rows:
            pick = np.random.default_rng(self.seed).choice(X.shape[0], self.max_rows, replace=False)
            X, y = X[pick], y[pick]
        self.clf = LogisticRegression(C=self.C, max_iter=1000)
        self.clf.fit(X, y)
        return self

    def predict_all(self, ds: DecisionSet) -> np.ndarray:
        P = self.clf.predict_proba(self._features(ds))
        full = np.zeros((len(ds), 6))
        full[:, self.clf.classes_] = P
        return renormalise(full + 1e-9, ds.legal_matrix())
