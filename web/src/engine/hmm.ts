// Hidden Markov model algorithms (port of src/mindreader/hmm/core.py and categorical.py).
// B[t][j] = P(o_t | s_t = j) for the observations actually seen; all matrices are plain number[][].

export type Mat = number[][];

export interface ForwardResult { alpha: Mat; c: number[]; loglik: number }

export function forward(pi: number[], A: Mat, B: Mat): ForwardResult {
  const T = B.length, K = pi.length;
  const alpha: Mat = [];
  const c: number[] = [];
  let prev = pi.map((p, j) => p * B[0][j]);
  let s = prev.reduce((x, y) => x + y, 0);
  c.push(s);
  alpha.push(prev.map((v) => v / s));
  for (let t = 1; t < T; t++) {
    const a = new Array<number>(K).fill(0);
    for (let j = 0; j < K; j++) {
      let acc = 0;
      for (let i = 0; i < K; i++) acc += alpha[t - 1][i] * A[i][j];
      a[j] = acc * B[t][j];
    }
    s = a.reduce((x, y) => x + y, 0);
    c.push(s);
    alpha.push(a.map((v) => v / s));
  }
  return { alpha, c, loglik: c.reduce((acc, v) => acc + Math.log(v), 0) };
}

export function backward(A: Mat, B: Mat, c: number[]): Mat {
  const T = B.length, K = A.length;
  const beta: Mat = new Array(T);
  beta[T - 1] = new Array<number>(K).fill(1);
  for (let t = T - 2; t >= 0; t--) {
    const row = new Array<number>(K).fill(0);
    for (let i = 0; i < K; i++) {
      let acc = 0;
      for (let j = 0; j < K; j++) acc += A[i][j] * B[t + 1][j] * beta[t + 1][j];
      row[i] = acc / c[t + 1];
    }
    beta[t] = row;
  }
  return beta;
}

export interface Posteriors { gamma: Mat; xiSum: Mat; loglik: number; alpha: Mat; beta: Mat }

export function posteriors(pi: number[], A: Mat, B: Mat): Posteriors {
  const { alpha, c, loglik } = forward(pi, A, B);
  const beta = backward(A, B, c);
  const K = pi.length;
  const gamma = alpha.map((a, t) => {
    const g = a.map((v, j) => v * beta[t][j]);
    const s = g.reduce((x, y) => x + y, 0);
    return g.map((v) => v / s);
  });
  const xiSum: Mat = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  for (let t = 0; t < B.length - 1; t++)
    for (let i = 0; i < K; i++)
      for (let j = 0; j < K; j++)
        xiSum[i][j] += alpha[t][i] * A[i][j] * B[t + 1][j] * beta[t + 1][j] / c[t + 1];
  return { gamma, xiSum, loglik, alpha, beta };
}

export interface ViterbiResult { path: number[]; logprob: number; delta: Mat; psi: number[][] }

export function viterbi(pi: number[], A: Mat, B: Mat): ViterbiResult {
  const T = B.length, K = pi.length;
  const L = (v: number) => (v > 0 ? Math.log(v) : -Infinity);
  const delta: Mat = [pi.map((p, j) => L(p) + L(B[0][j]))];
  const psi: number[][] = [new Array<number>(K).fill(0)];
  for (let t = 1; t < T; t++) {
    const d = new Array<number>(K), ps = new Array<number>(K);
    for (let j = 0; j < K; j++) {
      let best = -Infinity, arg = 0;
      for (let i = 0; i < K; i++) {
        const v = delta[t - 1][i] + L(A[i][j]);
        if (v > best) { best = v; arg = i; }
      }
      d[j] = best + L(B[t][j]);
      ps[j] = arg;
    }
    delta.push(d);
    psi.push(ps);
  }
  const path = new Array<number>(T);
  let last = 0;
  for (let j = 1; j < K; j++) if (delta[T - 1][j] > delta[T - 1][last]) last = j;
  path[T - 1] = last;
  for (let t = T - 1; t > 0; t--) path[t - 1] = psi[t][path[t]];
  return { path, logprob: delta[T - 1][last], delta, psi };
}

/** One Baum-Welch iteration for a categorical HMM on one sequence; returns new parameters and the old loglik. */
export function baumWelchStep(pi: number[], A: Mat, E: Mat, obs: number[]): { pi: number[]; A: Mat; E: Mat; loglik: number } {
  const B = obs.map((o) => E.map((row) => row[o]));
  const { gamma, xiSum, loglik } = posteriors(pi, A, B);
  const K = pi.length, M = E[0].length;
  const newPi = gamma[0].slice();
  const newA = xiSum.map((row) => {
    const s = row.reduce((x, y) => x + y, 0);
    return row.map((v) => (s > 0 ? v / s : 1 / K));
  });
  const newE: Mat = Array.from({ length: K }, () => new Array<number>(M).fill(0));
  obs.forEach((o, t) => { for (let k = 0; k < K; k++) newE[k][o] += gamma[t][k]; });
  newE.forEach((row) => { const s = row.reduce((x, y) => x + y, 0); for (let m = 0; m < M; m++) row[m] = s > 0 ? row[m] / s : 1 / M; });
  return { pi: newPi, A: newA, E: newE, loglik };
}

/** Sticky transition matrix: stay with probability 1 − 1/duration, otherwise jump uniformly. */
export function stickyMatrix(K: number, duration: number): Mat {
  if (K === 1 || !isFinite(duration)) return Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => (i === j ? 1 : 0)));
  const stay = 1 - 1 / duration;
  return Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => (i === j ? stay : (1 - stay) / (K - 1))));
}
