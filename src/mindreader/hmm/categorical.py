"""A plain categorical HMM with Baum-Welch (EM) training, written for learning and for checking against hmmlearn.

Baum-Welch alternates
  E-step: run forward-backward with the current (π, A, B) to get γ_t(i) and Σ_t ξ_t(i, j) for every sequence;
  M-step: re-estimate with expected counts
      π_i  ∝ Σ_seq γ_1(i) + p_π
      A_ij ∝ Σ_seq Σ_t ξ_t(i, j) + p_A
      B_ik ∝ Σ_seq Σ_t γ_t(i) [o_t = k] + p_B
(p_* are optional Dirichlet pseudo-counts; with all p = 0 this is maximum likelihood and the log-likelihood
never decreases from one iteration to the next: EM maximises a lower bound that touches the likelihood at the
current parameters. With pseudo-counts it is MAP-EM and the log posterior never decreases.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import posteriors, sample_states, viterbi

__all__ = ["CategoricalHMM"]


def _normalise(x: np.ndarray, axis: int = -1) -> np.ndarray:
    s = x.sum(axis=axis, keepdims=True)
    return np.divide(x, s, out=np.full_like(x, 1.0 / x.shape[axis]), where=s > 0)


@dataclass
class CategoricalHMM:
    n_states: int
    n_symbols: int
    pseudo_pi: float = 0.0
    pseudo_A: float = 0.0
    pseudo_B: float = 0.0
    seed: int = 0
    pi: np.ndarray | None = None
    A: np.ndarray | None = None
    B: np.ndarray | None = None
    history: list = field(default_factory=list)

    def init_random(self, rng: np.random.Generator | None = None) -> "CategoricalHMM":
        rng = rng or np.random.default_rng(self.seed)
        K, M = self.n_states, self.n_symbols
        self.pi = rng.dirichlet(np.ones(K))
        self.A = rng.dirichlet(np.ones(K) * 2 + 8 * np.eye(K)[0], size=K)
        self.A = np.array([np.roll(r, i) for i, r in enumerate(self.A)])   # make it diagonal-heavy
        self.B = rng.dirichlet(np.ones(M), size=K)
        return self

    def _split(self, X, lengths):
        X = np.asarray(X, dtype=np.int64).ravel()
        if lengths is None:
            lengths = [len(X)]
        out, start = [], 0
        for L in lengths:
            out.append(X[start:start + L])
            start += L
        return out

    def log_emissions(self, obs: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.log(self.B[:, obs].T)

    def score(self, X, lengths=None) -> float:
        return float(sum(posteriors(self.pi, self.A, self.log_emissions(o), want_xi=False)[2]
                         for o in self._split(X, lengths)))

    def em_step(self, seqs) -> float:
        K, M = self.n_states, self.n_symbols
        pi_c = np.zeros(K)
        A_c = np.zeros((K, K))
        B_c = np.zeros((K, M))
        ll = 0.0
        for o in seqs:
            gamma, xi_sum, l = posteriors(self.pi, self.A, self.log_emissions(o))
            ll += l
            pi_c += gamma[0]
            A_c += xi_sum
            for k in range(M):
                B_c[:, k] += gamma[o == k].sum(axis=0)
        self.pi = _normalise(pi_c + self.pseudo_pi)
        self.A = _normalise(A_c + self.pseudo_A, axis=1)
        self.B = _normalise(B_c + self.pseudo_B, axis=1)
        return ll

    def fit(self, X, lengths=None, n_iter: int = 100, tol: float = 1e-8, init: bool = True) -> "CategoricalHMM":
        seqs = self._split(X, lengths)
        if init or self.pi is None:
            self.init_random()
        self.history = []
        prev = -np.inf
        for _ in range(n_iter):
            ll = self.em_step(seqs)   # log-likelihood of the parameters *before* this update
            self.history.append(ll)
            if ll - prev < tol:
                break
            prev = ll
        return self

    def predict(self, X, lengths=None) -> np.ndarray:
        with np.errstate(divide="ignore"):
            lp, lA = np.log(self.pi), np.log(self.A)
        return np.concatenate([viterbi(lp, lA, self.log_emissions(o))[0] for o in self._split(X, lengths)])

    def predict_proba(self, X, lengths=None) -> np.ndarray:
        return np.vstack([posteriors(self.pi, self.A, self.log_emissions(o), want_xi=False)[0]
                          for o in self._split(X, lengths)])

    def sample(self, T: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(self.seed)
        s = sample_states(self.pi, self.A, T, rng)
        cum = np.cumsum(self.B, axis=1)
        o = np.array([min(int(np.searchsorted(cum[k], u, side="right")), self.n_symbols - 1)
                      for k, u in zip(s, rng.random(T))])
        return o, s
