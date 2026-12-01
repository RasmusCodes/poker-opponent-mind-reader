// Special functions, ported from src/mindreader/bayes/special.py (same algorithms; checked by tests/parity.test.ts).

const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];

/** log Γ(x) by the Lanczos approximation (g = 7, 9 terms); reflection formula below 0.5. */
export function lgamma(x: number): number {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  const z = x - 1;
  let a = LANCZOS[0];
  const t = z + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

export function logBeta(a: number, b: number): number {
  return lgamma(a) + lgamma(b) - lgamma(a + b);
}

/** ψ(x): recurrence up to x ≥ 10, then the asymptotic series (error below 1e-13). */
export function digamma(x: number): number {
  let acc = 0;
  while (x < 10) { acc -= 1 / x; x += 1; }
  const f = 1 / (x * x);
  const series = f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))));
  return acc + Math.log(x) - 0.5 / x - series;
}

const TINY = 1e-300;

function betacf(a: number, b: number, x: number): number {
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 500; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d; h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-15) return h;
  }
  return h;
}

/** Regularised incomplete beta I_x(a, b) = Beta(a, b) CDF at x. */
export function betaincReg(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = a * Math.log(x) + b * Math.log1p(-x) - logBeta(a, b);
  if (x < (a + 1) / (a + b + 2)) return Math.exp(front) * betacf(a, b, x) / a;
  return 1 - Math.exp(front) * betacf(b, a, 1 - x) / b;
}

export function betaLogPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return -Infinity;
  return (a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x) - logBeta(a, b);
}

/** Beta quantile: Newton steps kept inside a bisection bracket. */
export function betaPpf(q: number, a: number, b: number): number {
  if (q <= 0) return 0;
  if (q >= 1) return 1;
  let lo = 0, hi = 1, x = a / (a + b);
  for (let i = 0; i < 200; i++) {
    const f = betaincReg(a, b, x) - q;
    if (Math.abs(f) < 1e-12) return x;
    if (f > 0) hi = x; else lo = x;
    const dens = Math.exp(betaLogPdf(x, a, b));
    let ok = false;
    if (dens > 0 && isFinite(dens)) {
      const xn = x - f / dens;
      if (xn > lo && xn < hi) {
        ok = true;
        if (Math.abs(xn - x) < 1e-12 * Math.max(1, Math.abs(x))) return xn;
        x = xn;
      }
    }
    if (!ok) x = 0.5 * (lo + hi);
    if (hi - lo < 1e-12) return 0.5 * (lo + hi);
  }
  return x;
}

export function logsumexp(xs: number[]): number {
  const m = Math.max(...xs);
  if (!isFinite(m)) return m;
  let s = 0;
  for (const v of xs) s += Math.exp(v - m);
  return m + Math.log(s);
}
