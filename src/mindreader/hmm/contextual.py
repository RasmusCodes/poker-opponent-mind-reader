"""The contextual HMM: hidden behavioural states whose emissions depend on the situation.

Generative story for one player
--------------------------------
    s_1 ~ π,   s_{h+1} | s_h ~ A[s_h, ·]                       one hidden state per hand h (held within a hand)
    a_d | s_h, c_d ~ Categorical(θ[s_h, c_d, ·])               each decision d of hand h, in situation c_d
    b_d | s_h, a_d ~ Categorical(φ[s_h, g(a_d), ·])           hand-strength bucket, observed only at showdown

So the emission of a hand is a product over its decisions, and the forward-backward machinery of ``core`` applies
unchanged once each hand's log-likelihood under every state is summed:  log b_h(s) = Σ_d log θ[s, c_d, a_d] (+ φ).

The situation tables θ[s, ·, ·] are smoothed along the context tree (``bayes.hierarchical.smooth_tree``) with each
family root shrunk towards the population's distribution, so a state that rarely meets a situation behaves like
the population there instead of like noise. The transition matrix gets a "sticky" Dirichlet prior (extra mass κ_A
on the diagonal, Fox et al. 2008), which encodes the belief that behaviour persists over many hands.

Training is MAP-EM (Baum-Welch with pseudo-counts) over many players' sequences, using the batched
forward-backward. ``filter`` gives the causal (online) quantities used for prediction: before each decision the
belief over states comes only from earlier decisions; showdown cards update the belief only once the hand ends.
With ``switching=False`` the transition matrix is the identity: each player keeps one type for ever, which is
the static mixture ("player type") model that the research questions compare against.
"""
from __future__ import annotations

import json

import numpy as np

from ..bayes.hierarchical import ContextTree, smooth_tree
from ..poker.context import (BET_LARGE, BET_SMALL, CALL, CHECK, FAMILIES, FOLD, N_GROUPS, POST_FACING,
                             POST_UNOPENED, PRE_FACING_RAISE, PRE_OPTION, PRE_UNRAISED, RAISE)
from .core import batch_posteriors, viterbi

__all__ = ["ContextualHMM"]

N_BUCKETS = 3


class ContextualHMM:
    def __init__(self, n_states: int, tree: ContextTree, kappa: float = 8.0, root_kappa: float = 20.0,
                 strength_kappa: float = 10.0, use_strength: bool = True, sticky: float = 50.0,
                 trans_pseudo: float = 1.0, pi_pseudo: float = 1.0, switching: bool = True, seed: int = 0):
        self.K = int(n_states)
        self.tree = tree
        self.kappa = kappa
        self.root_kappa = root_kappa
        self.strength_kappa = strength_kappa
        self.use_strength = use_strength
        self.sticky = sticky
        self.trans_pseudo = trans_pseudo
        self.pi_pseudo = pi_pseudo
        self.switching = switching
        self.seed = seed
        self.n_actions = 6
        self.theta_pop = None
        self.phi_pop = None
        self.theta = None
        self.phi = None
        self.pi = np.full(self.K, 1.0 / self.K)
        self.A = self._default_A()
        self.history: list = []
        self.fit_info: dict = {}

    # ------------------------------------------------------------------------------------------- set-up
    def _default_A(self, stay: float = 0.98) -> np.ndarray:
        if not self.switching or self.K == 1:
            return np.eye(self.K)
        A = np.full((self.K, self.K), (1 - stay) / (self.K - 1))
        np.fill_diagonal(A, stay)
        return A

    def _roots(self) -> np.ndarray:
        return np.arange(len(FAMILIES))

    def fit_population(self, ds) -> "ContextualHMM":
        C, A = len(self.tree), self.n_actions
        counts = np.bincount(ds.leaf * A + ds.action, minlength=C * A).reshape(C, A).astype(float)
        self.theta_pop = smooth_tree(counts, self.tree, kappa=self.kappa, root_kappa=1.0)
        g = ds.groups()
        obs = (ds.bucket >= 0) & (g >= 0)
        pc = np.ones((N_GROUPS, N_BUCKETS))
        np.add.at(pc, (g[obs], ds.bucket[obs]), 1.0)
        self.phi_pop = pc / pc.sum(axis=1, keepdims=True)
        return self

    def _prep(self, ds) -> dict:
        step_of, step_player, step_hand, bounds = ds.steps()
        g = ds.groups()
        obs = ((ds.bucket >= 0) & (g >= 0)) if self.use_strength else np.zeros(len(ds), dtype=bool)
        change = np.ones(len(ds), dtype=bool)
        change[1:] = step_of[1:] != step_of[:-1]
        dec_bounds = np.append(np.flatnonzero(change), len(ds))
        return {"step_of": step_of, "bounds": bounds, "g": g, "obs": obs, "S": len(step_player),
                "dec_bounds": dec_bounds, "step_player": step_player}

    # ------------------------------------------------------------------------------------------- EM
    def _log_dec(self, ds, prep) -> np.ndarray:
        with np.errstate(divide="ignore"):
            lt = np.log(np.maximum(self.theta[:, ds.leaf, ds.action], 1e-300)).T
            o = prep["obs"]
            if self.use_strength and o.any():
                lt[o] += np.log(self.phi[:, prep["g"][o], ds.bucket[o]]).T
        return lt

    def step_loglik(self, ds, prep=None) -> np.ndarray:
        prep = prep or self._prep(ds)
        lt = self._log_dec(ds, prep)
        S = prep["S"]
        return np.stack([np.bincount(prep["step_of"], weights=lt[:, k], minlength=S) for k in range(self.K)], axis=1)

    def e_step(self, ds, prep):
        logB = self.step_loglik(ds, prep)
        b = prep["bounds"]
        seqs = [logB[b[i]:b[i + 1]] for i in range(len(b) - 1)]
        gammas, xi, pi_c, lls = batch_posteriors(self.pi, self.A, seqs)
        return np.vstack(gammas), xi, pi_c, float(lls.sum()), lls

    def m_step(self, ds, prep, gamma, xi=None, pi_c=None) -> None:
        K, C, A = self.K, len(self.tree), self.n_actions
        w = gamma[prep["step_of"]]
        flat = ds.leaf * A + ds.action
        counts = np.stack([np.bincount(flat, weights=w[:, k], minlength=C * A).reshape(C, A) for k in range(K)])
        base = self.theta_pop[self._roots()]
        self.theta = smooth_tree(counts, self.tree, kappa=self.kappa, root_kappa=self.root_kappa, base=base)
        self.phi = np.broadcast_to(self.phi_pop, (K, N_GROUPS, N_BUCKETS)).copy()
        if self.use_strength:
            o = prep["obs"]
            if o.any():
                pc = np.zeros((K, N_GROUPS, N_BUCKETS))
                gi, bi, wo = prep["g"][o], ds.bucket[o], w[o]
                for k in range(K):
                    np.add.at(pc[k], (gi, bi), wo[:, k])
                self.phi = (pc + self.strength_kappa * self.phi_pop[None]) / (
                    pc.sum(axis=2, keepdims=True) + self.strength_kappa)
        if pi_c is not None:
            p = pi_c + self.pi_pseudo
            self.pi = p / p.sum()
        if xi is not None and self.switching and K > 1:
            M = xi + self.trans_pseudo + self.sticky * np.eye(K)
            self.A = M / M.sum(axis=1, keepdims=True)

    def _block_features(self, ds, prep, block: int):
        """Per (player, block of hands) action frequencies at the family×street level, smoothed to the population."""
        paths = self.tree.paths_matrix()
        lvl1 = paths[ds.leaf, 1]
        lvl1 = np.where(lvl1 >= 0, lvl1, paths[ds.leaf, 0])
        cells, cell_idx = np.unique(lvl1, return_inverse=True)
        A = self.n_actions
        step_of, bounds = prep["step_of"], prep["bounds"]
        # block id per step: blocks restart for every player
        S = prep["S"]
        step_block = np.empty(S, dtype=np.int64)
        nb = 0
        for i in range(len(bounds) - 1):
            L = bounds[i + 1] - bounds[i]
            k = max(1, int(np.ceil(L / block)))
            step_block[bounds[i]:bounds[i + 1]] = nb + np.minimum(np.arange(L) * k // max(L, 1), k - 1)
            nb += k
        dec_block = step_block[step_of]
        cnt = np.bincount(dec_block * (len(cells) * A) + cell_idx * A + ds.action,
                          minlength=nb * len(cells) * A).reshape(nb, len(cells), A).astype(float)
        pop = self.theta_pop[cells]
        feat = (cnt + 5.0 * pop[None]) / (cnt.sum(axis=2, keepdims=True) + 5.0)
        legal = self.tree.legal[np.asarray(self.tree.family)[cells]]          # (cells, A): keep legal actions only
        return feat[:, legal], step_block, cnt.sum(axis=(1, 2))

    def _init_gamma(self, ds, prep, rng, method: str) -> np.ndarray:
        K, S = self.K, prep["S"]
        if K == 1:
            return np.ones((S, 1))
        if method == "random":
            labels = rng.integers(0, K, size=len(prep["bounds"]) - 1)
            g = np.full((S, K), 0.3 / max(K - 1, 1))
            for i, lab in enumerate(labels):
                g[prep["bounds"][i]:prep["bounds"][i + 1], lab] = 0.7
            return g / g.sum(axis=1, keepdims=True)
        from sklearn.cluster import KMeans
        block = 10 ** 9 if (method == "players" or not self.switching) else 40
        feat, step_block, weight = self._block_features(ds, prep, block)
        km = KMeans(n_clusters=K, n_init=4, random_state=int(rng.integers(1 << 30)))
        lab = km.fit_predict(np.log(feat), sample_weight=np.maximum(weight, 1.0))
        g = np.full((S, K), 0.2 / (K - 1))
        g[np.arange(S), lab[step_block]] = 0.8
        return g

    def fit(self, ds, n_iter: int = 40, tol: float = 1e-5, restarts: int = 2, init: str = "blocks",
            verbose: bool = False) -> "ContextualHMM":
        """MAP-EM with restarts; keeps the run with the highest final log-likelihood. tol is per decision."""
        if self.theta_pop is None:
            self.fit_population(ds)
        prep = self._prep(ds)
        D = len(ds)
        best = None
        for r in range(restarts):
            rng = np.random.default_rng(self.seed + 7919 * r)
            method = init if r == 0 else "random"
            self.pi = np.full(self.K, 1.0 / self.K)
            self.A = self._default_A()
            self.m_step(ds, prep, self._init_gamma(ds, prep, rng, method))
            hist = []
            for it in range(n_iter):
                gamma, xi, pi_c, ll, _ = self.e_step(ds, prep)
                hist.append(ll)
                if verbose:
                    print(f"  restart {r} iter {it:3d} loglik/decision {ll / D:.6f}", flush=True)
                if it > 0 and abs(hist[-1] - hist[-2]) < tol * D:
                    break
                self.m_step(ds, prep, gamma, xi, pi_c)
            ll = self.e_step(ds, prep)[3]
            hist.append(ll)
            if best is None or ll > best[0]:
                best = (ll, self.pi.copy(), self.A.copy(), self.theta.copy(), self.phi.copy(), hist, method)
        ll, self.pi, self.A, self.theta, self.phi, self.history, method = best
        self.fit_info = {"loglik": ll, "loglik_per_decision": ll / D, "iterations": len(self.history) - 1,
                         "restarts": restarts, "init": method, "n_decisions": int(D), "n_steps": int(prep["S"])}
        return self

    # ------------------------------------------------------------------------------------------- inference
    def smooth(self, ds) -> np.ndarray:
        prep = self._prep(ds)
        return self.e_step(ds, prep)[0]

    def loglik(self, ds) -> float:
        return self.e_step(ds, self._prep(ds))[3]

    def viterbi(self, ds) -> np.ndarray:
        prep = self._prep(ds)
        logB = self.step_loglik(ds, prep)
        with np.errstate(divide="ignore"):
            lp, lA = np.log(self.pi), np.log(self.A)
        b = prep["bounds"]
        return np.concatenate([viterbi(lp, lA, logB[b[i]:b[i + 1]])[0] for i in range(len(b) - 1)])

    def filter(self, ds, start: np.ndarray | None = None) -> dict:
        """Causal predictions. pred[d] = P(a_d | everything before d) renormalised over d's legal actions;
        prior[s] = state belief at the start of step s; post[s] = belief after step s (incl. showdown)."""
        prep = self._prep(ds)
        D, S, K = len(ds), prep["S"], self.K
        pred = np.zeros((D, self.n_actions))
        prior_steps = np.zeros((S, K))
        post_steps = np.zeros((S, K))
        lm = ds.legal_matrix().astype(float)
        theta, phi, A = self.theta, self.phi, self.A
        leaf, act, g, bucket, obs = ds.leaf, ds.action, prep["g"], ds.bucket, prep["obs"]
        db, b = prep["dec_bounds"], prep["bounds"]
        for i in range(len(b) - 1):
            belief = self.pi.copy() if start is None else start.copy()
            for s in range(b[i], b[i + 1]):
                prior_steps[s] = belief
                post = belief
                d0, d1 = db[s], db[s + 1]
                for d in range(d0, d1):
                    th = theta[:, leaf[d], :]
                    p = (post @ th) * lm[d]
                    z = p.sum()
                    pred[d] = p / z if z > 0 else lm[d] / lm[d].sum()
                    post = post * th[:, act[d]]
                    post = post / post.sum()
                if self.use_strength:
                    for d in range(d0, d1):
                        if obs[d]:
                            post = post * phi[:, g[d], bucket[d]]
                            post = post / post.sum()
                post_steps[s] = post
                belief = post @ A
        return {"pred": pred, "prior": prior_steps, "post": post_steps, "step_of": prep["step_of"],
                "step_player": prep["step_player"]}

    # ------------------------------------------------------------------------------------------- reading the states
    def state_profiles(self) -> list[dict]:
        """Interpretable summaries of each state from its family-level (root) distributions."""
        th, ph = self.theta, self.phi
        pop = self.theta_pop
        out = []

        def stats(t, p):
            vpip = 1 - t[PRE_UNRAISED, FOLD]
            pfr = t[PRE_UNRAISED, RAISE]
            three = t[PRE_FACING_RAISE, RAISE]
            bet = 1 - t[POST_UNOPENED, CHECK]
            big = t[POST_UNOPENED, BET_LARGE] / max(t[POST_UNOPENED, BET_SMALL] + t[POST_UNOPENED, BET_LARGE], 1e-12)
            fold_bet = t[POST_FACING, FOLD]
            raise_bet = t[POST_FACING, RAISE]
            af = (bet + raise_bet) / max(t[POST_FACING, CALL] + t[POST_UNOPENED, CHECK] * 0 + 1e-12, 1e-12)
            ent = float(np.mean([-(np.where(t[f] > 0, t[f] * np.log(np.maximum(t[f], 1e-300)), 0)).sum()
                                 for f in range(len(FAMILIES))]))
            d = {"open_or_limp": vpip, "raise_first_in": pfr, "reraise_vs_raise": three,
                 "fold_vs_raise_pre": t[PRE_FACING_RAISE, FOLD], "bet_when_checked_to": bet, "big_bet_share": big,
                 "fold_vs_bet": fold_bet, "raise_vs_bet": raise_bet, "call_vs_bet": t[POST_FACING, CALL],
                 "aggression_ratio": af, "entropy": ent}
            if p is not None:
                d.update({"bluff_share": p[2, 0], "value_share": p[2, 2], "call_weak_share": p[3, 0]})
            return {k: float(v) for k, v in d.items()}

        ref = stats(pop[self._roots()], self.phi_pop)
        for k in range(self.K):
            s = stats(th[k][self._roots()], ph[k] if ph is not None else None)
            s["label"] = describe_state(s, ref)
            s["stationary_share"] = float(self.stationary()[k])
            out.append(s)
        return out

    def stationary(self) -> np.ndarray:
        if not self.switching or self.K == 1:
            return self.pi.copy()
        w, v = np.linalg.eig(self.A.T)
        i = int(np.argmin(np.abs(w - 1)))
        p = np.real(v[:, i])
        p = np.abs(p) / np.abs(p).sum()
        return p

    def expected_duration(self) -> np.ndarray:
        """Mean number of hands a state lasts once entered: 1 / (1 − A_ii)."""
        return 1.0 / np.maximum(1.0 - np.diag(self.A), 1e-12)

    # ------------------------------------------------------------------------------------------- io
    def to_json(self, max_level: int | None = None) -> dict:
        cells = np.arange(len(self.tree))
        if max_level is not None:
            cells = cells[np.asarray(self.tree.level) <= max_level]
        return {"n_states": self.K, "switching": self.switching, "pi": self.pi.tolist(), "A": self.A.tolist(),
                "theta": np.round(self.theta[:, cells, :], 6).tolist(), "theta_pop": np.round(self.theta_pop[cells], 6).tolist(),
                "phi": np.round(self.phi, 6).tolist(), "phi_pop": np.round(self.phi_pop, 6).tolist(),
                "cells": [self.tree.keys[c] for c in cells],
                "hyper": {"kappa": self.kappa, "root_kappa": self.root_kappa, "strength_kappa": self.strength_kappa,
                          "sticky": self.sticky, "trans_pseudo": self.trans_pseudo, "use_strength": self.use_strength},
                "fit": self.fit_info}

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f)


def describe_state(s: dict, ref: dict) -> str:
    """Name a state relative to the population (a probabilistic behavioural hypothesis, not a personality)."""
    parts = []
    loose = s["open_or_limp"] / max(ref["open_or_limp"], 1e-9)
    parts.append("loose" if loose > 1.25 else ("tight" if loose < 0.8 else "standard-range"))
    aggr = (s["raise_first_in"] + s["bet_when_checked_to"] + s["raise_vs_bet"]) / max(
        ref["raise_first_in"] + ref["bet_when_checked_to"] + ref["raise_vs_bet"], 1e-9)
    passive_call = s["call_vs_bet"] / max(ref["call_vs_bet"], 1e-9)
    if aggr > 1.2:
        parts.append("aggressive")
    elif aggr < 0.8 or passive_call > 1.25:
        parts.append("passive")
    if "bluff_share" in s:
        if s["bluff_share"] > ref["bluff_share"] * 1.25:
            parts.append("bluff-heavy")
        elif s["value_share"] > ref["value_share"] * 1.2 and s["bluff_share"] < ref["bluff_share"]:
            parts.append("value-heavy")
    if s["entropy"] > ref["entropy"] * 1.12:
        parts.append("unpredictable")
    return " ".join(parts)
