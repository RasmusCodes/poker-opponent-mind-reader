"""Hidden Markov model algorithms, written out step by step.

Notation (Rabiner 1989): hidden states s_t ∈ {1..K}, observations o_t, t = 1..T.
    π_i  = P(s_1 = i)                      initial distribution
    A_ij = P(s_{t+1} = j | s_t = i)         transition matrix (rows sum to 1)
    b_t(j) = P(o_t | s_t = j)               emission likelihood of what was actually observed at time t

Every function here takes the emission likelihoods as a (T × K) array (or their logs), so the same code serves a
plain categorical HMM, the poker model whose emission is a product over a hand's decisions, and anything else.

Forward:   α_t(j) = P(o_1..o_t, s_t = j)          α_1 = π ⊙ b_1,      α_t = (α_{t−1} A) ⊙ b_t
Backward:  β_t(i) = P(o_{t+1}..o_T | s_t = i)      β_T = 1,            β_t = A (b_{t+1} ⊙ β_{t+1})
Likelihood P(o_1..o_T) = Σ_j α_T(j)
Smoothing  γ_t(i) = P(s_t = i | all o) = α_t(i) β_t(i) / P(o)
Pairwise   ξ_t(i,j) = P(s_t = i, s_{t+1} = j | all o) = α_t(i) A_ij b_{t+1}(j) β_{t+1}(j) / P(o)
Viterbi    δ_t(j) = max over paths ending in j of log P(path, o_1..o_t);  δ_t = max_i(δ_{t−1}(i) + log A_ij) + log b_t(j)

α_t shrinks geometrically with t and underflows double precision after a few hundred steps, so the practical
versions either rescale every step (``forward``: α̂_t = α_t / P(o_1..o_t), c_t = P(o_t | o_1..o_{t−1}),
log P(o) = Σ log c_t) or work in log space (``forward_log`` with log-sum-exp). Both are here and are tested
against brute-force enumeration of all K^T paths on small problems.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..bayes.special import logsumexp

__all__ = ["forward", "backward", "posteriors", "forward_log", "backward_log", "viterbi", "brute_force",
           "sample_states", "filter_step", "scale_log_emissions"]


def scale_log_emissions(logB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn log-likelihoods into likelihoods safely: B_t = exp(logB_t − m_t), returning (B, m)."""
    logB = np.asarray(logB, dtype=float)
    m = np.max(logB, axis=1)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.exp(logB - m[:, None]), m


def forward(pi: np.ndarray, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Scaled forward pass. Returns (α̂ (T×K), c (T), log-likelihood). B may be row-scaled; the caller then adds
    the row offsets to the log-likelihood (see ``posteriors``)."""
    T, K = B.shape
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[0]
    c[0] = a.sum()
    if c[0] <= 0:
        raise FloatingPointError("zero likelihood at t=0")
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        if c[t] <= 0:
            raise FloatingPointError(f"zero likelihood at t={t}")
        alpha[t] = a / c[t]
    return alpha, c, float(np.sum(np.log(c)))


def backward(A: np.ndarray, B: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Scaled backward pass using the forward pass's scale factors: β̂_t = β_t / Π_{u>t} c_u."""
    T, K = B.shape
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
    return beta


def posteriors(pi: np.ndarray, A: np.ndarray, logB: np.ndarray, want_xi: bool = True):
    """Forward-backward from log emission likelihoods.

    Returns (γ (T×K), Σ_t ξ_t (K×K) or None, log-likelihood). With scaled quantities
    γ_t = α̂_t ⊙ β̂_t (already normalised) and ξ_t = α̂_t[:,None] · A · (b_{t+1} ⊙ β̂_{t+1})[None,:] / c_{t+1}.
    """
    B, m = scale_log_emissions(logB)
    alpha, c, ll = forward(pi, A, B)
    beta = backward(A, B, c)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)  # guards against rounding drift
    xi_sum = None
    if want_xi and len(B) > 1:
        # Σ_t α̂_t[i] A_ij b_{t+1}[j] β̂_{t+1}[j] / c_{t+1}, vectorised over t
        right = B[1:] * beta[1:] / c[1:, None]           # (T−1, K)
        xi_sum = A * (alpha[:-1].T @ right)               # (K, K)
    elif want_xi:
        xi_sum = np.zeros_like(A)
    return gamma, xi_sum, ll + float(m.sum())


def forward_log(log_pi: np.ndarray, log_A: np.ndarray, log_B: np.ndarray) -> tuple[np.ndarray, float]:
    """Log-space forward pass: log α_t(j) = logsumexp_i(log α_{t−1}(i) + log A_ij) + log b_t(j)."""
    T, K = log_B.shape
    la = np.empty((T, K))
    la[0] = log_pi + log_B[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + log_A, axis=0) + log_B[t]
    return la, float(logsumexp(la[-1]))


def backward_log(log_A: np.ndarray, log_B: np.ndarray) -> np.ndarray:
    T, K = log_B.shape
    lb = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(log_A + (log_B[t + 1] + lb[t + 1])[None, :], axis=1)
    return lb


def viterbi(log_pi: np.ndarray, log_A: np.ndarray, log_B: np.ndarray, return_trellis: bool = False):
    """Most probable state path (dynamic programming over the trellis).

    δ_1(j) = log π_j + log b_1(j);  δ_t(j) = max_i [δ_{t−1}(i) + log A_ij] + log b_t(j),  ψ_t(j) = argmax_i.
    The best final state is argmax_j δ_T(j); follow ψ backwards to recover the path. Works in log space, so it
    never underflows. Returns (path, log P(best path, o)) and optionally (δ, ψ) for visualisation.
    """
    T, K = log_B.shape
    delta = np.empty((T, K))
    psi = np.zeros((T, K), dtype=np.int64)
    delta[0] = log_pi + log_B[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A       # scores[i, j]
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(K)] + log_B[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    best = float(delta[-1, path[-1]])
    if return_trellis:
        return path, best, delta, psi
    return path, best


def brute_force(pi: np.ndarray, A: np.ndarray, B: np.ndarray):
    """Enumerate all K^T paths (tests only): returns (log P(o), γ, best path, best log joint)."""
    T, K = B.shape
    total = 0.0
    gamma = np.zeros((T, K))
    best, best_path = -np.inf, None
    for path in itertools.product(range(K), repeat=T):
        p = pi[path[0]] * B[0, path[0]]
        for t in range(1, T):
            p *= A[path[t - 1], path[t]] * B[t, path[t]]
        total += p
        for t, s in enumerate(path):
            gamma[t, s] += p
        if p > 0 and np.log(p) > best:
            best, best_path = np.log(p), np.array(path)
    return np.log(total), gamma / total, best_path, best


def sample_states(pi: np.ndarray, A: np.ndarray, T: int, rng: np.random.Generator) -> np.ndarray:
    s = np.empty(T, dtype=np.int64)
    s[0] = rng.choice(len(pi), p=pi)
    cum = np.cumsum(A, axis=1)
    u = rng.random(T)
    for t in range(1, T):
        s[t] = min(int(np.searchsorted(cum[s[t - 1]], u[t], side="right")), len(pi) - 1)
    return s


def batch_posteriors(pi: np.ndarray, A: np.ndarray, logB_list: list, chunk: int = 64):
    """Forward-backward for many sequences at once (same π, A), vectorised across sequences.

    Sequences are sorted by length and processed in chunks; shorter sequences are padded and masked so that a
    padded step neither rescales α nor contributes to ξ. Returns (list of γ arrays in input order, Σ ξ over all
    sequences, Σ γ_1 over sequences, list of per-sequence log-likelihoods). Identical (to rounding) to calling
    ``posteriors`` on each sequence; tests/test_hmm_core.py checks this.
    """
    K = len(pi)
    n = len(logB_list)
    lengths = np.array([len(x) for x in logB_list])
    order = np.argsort(-lengths, kind="stable")
    gammas = [None] * n
    lls = np.zeros(n)
    xi_total = np.zeros((K, K))
    pi_counts = np.zeros(K)
    for start in range(0, n, chunk):
        idx = order[start:start + chunk]
        Bn = len(idx)
        T = int(lengths[idx].max())
        L = np.zeros((Bn, T, K))
        valid = np.zeros((Bn, T), dtype=bool)
        for b, i in enumerate(idx):
            L[b, : lengths[i]] = logB_list[i]
            valid[b, : lengths[i]] = True
        m = L.max(axis=2, keepdims=True)
        m = np.where(np.isfinite(m), m, 0.0)
        Bm = np.exp(L - m)
        Bm[~valid] = 1.0
        alpha = np.empty((Bn, T, K))
        c = np.ones((Bn, T))
        a = pi[None, :] * Bm[:, 0]
        c[:, 0] = a.sum(axis=1)
        alpha[:, 0] = a / c[:, 0:1]
        for t in range(1, T):
            a = (alpha[:, t - 1] @ A) * Bm[:, t]
            ct = a.sum(axis=1)
            v = valid[:, t]
            c[:, t] = np.where(v, ct, 1.0)
            alpha[:, t] = np.where(v[:, None], a / np.where(v, ct, 1.0)[:, None], alpha[:, t - 1])
        beta = np.ones((Bn, T, K))
        for t in range(T - 2, -1, -1):
            nxt = valid[:, t + 1]
            bt = (Bm[:, t + 1] * beta[:, t + 1]) @ A.T / c[:, t + 1:t + 2]
            beta[:, t] = np.where(nxt[:, None], bt, 1.0)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=2, keepdims=True)
        if T > 1:
            right = Bm[:, 1:] * beta[:, 1:] / c[:, 1:, None]
            right = np.where(valid[:, 1:, None], right, 0.0)
            xi_total += A * np.einsum("bti,btj->ij", alpha[:, :-1], right)
        pi_counts += gamma[:, 0].sum(axis=0)
        ll = np.sum(np.log(c), axis=1) + np.sum(np.where(valid, m[..., 0], 0.0), axis=1)
        for b, i in enumerate(idx):
            gammas[i] = gamma[b, : lengths[i]]
            lls[i] = ll[b]
    return gammas, xi_total, pi_counts, lls


def filter_step(prior: np.ndarray, likelihood: np.ndarray) -> tuple[np.ndarray, float]:
    """One Bayes update of the state belief: posterior ∝ prior ⊙ likelihood. Returns (posterior, log P(obs))."""
    joint = prior * likelihood
    z = joint.sum()
    if z <= 0:
        raise FloatingPointError("observation has zero probability under every state")
    return joint / z, float(np.log(z))
