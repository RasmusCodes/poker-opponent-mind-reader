// Beta-Binomial and Dirichlet helpers (see src/mindreader/bayes/beta_binomial.py, dirichlet.py).
import { betaLogPdf, betaPpf, logBeta } from "./special";

export interface BetaDist { a: number; b: number }

export const betaMean = (d: BetaDist): number => d.a / (d.a + d.b);
export const betaVar = (d: BetaDist): number => {
  const s = d.a + d.b;
  return (d.a * d.b) / (s * s * (s + 1));
};
export const betaUpdate = (d: BetaDist, k: number, n: number): BetaDist => ({ a: d.a + k, b: d.b + n - k });

export function betaInterval(d: BetaDist, level = 0.9): [number, number] {
  const lo = (1 - level) / 2;
  return [betaPpf(lo, d.a, d.b), betaPpf(1 - lo, d.a, d.b)];
}

/** Density on a grid of n points in (0, 1). */
export function betaPdfGrid(d: BetaDist, n = 201): { x: number[]; y: number[] } {
  const x: number[] = [], y: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = (i + 0.5) / n;
    x.push(v);
    y.push(Math.exp(betaLogPdf(v, d.a, d.b)));
  }
  return { x, y };
}

/** log P(sequence with k successes in n) under a Beta prior (the marginal likelihood, ordered). */
export const betaLogEvidence = (d: BetaDist, k: number, n: number): number =>
  logBeta(d.a + k, d.b + n - k) - logBeta(d.a, d.b);

/** Expected split-half reliability of raw frequencies over n trials when players' rates follow the prior. */
export const reliability = (n: number, d: BetaDist): number => n / (n + d.a + d.b);

/** Dirichlet posterior mean and per-component equal-tailed intervals (each marginal is a Beta). */
export function dirichletSummary(alpha: number[], level = 0.9): { mean: number[]; lo: number[]; hi: number[] } {
  const a0 = alpha.reduce((s, v) => s + v, 0);
  const mean = alpha.map((v) => v / a0);
  const lo: number[] = [], hi: number[] = [];
  alpha.forEach((v) => {
    const [l, h] = betaInterval({ a: v, b: a0 - v }, level);
    lo.push(l);
    hi.push(h);
  });
  return { mean, lo, hi };
}
