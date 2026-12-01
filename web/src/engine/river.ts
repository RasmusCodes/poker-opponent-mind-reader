// The polarised river game (port of src/mindreader/decision/river_game.py).
import { BetaDist, betaMean } from "./beta";
import { betaincReg, betaLogPdf } from "./special";
import { rng } from "./sampler";

export const price = (pot: number, bet: number): number => bet / (pot + 2 * bet);
export const mdf = (pot: number, bet: number): number => pot / (pot + bet);
export const evCall = (beta: number, pot: number, bet: number): number => beta * (pot + 2 * bet) - bet;

export function bayesCall(post: BetaDist, pot: number, bet: number) {
  const m = betaMean(post);
  const thr = price(pot, bet);
  return { mean: m, threshold: thr, call: m > thr, ev: evCall(m, pot, bet), pAbove: 1 - betaincReg(post.a, post.b, thr) };
}

/** Expected value of perfect information about β under the posterior (grid integration, 4001 points). */
export function evpi(post: BetaDist, pot: number, bet: number, grid = 4001): number {
  let wsum = 0, eMax = 0, eLin = 0;
  for (let i = 0; i < grid; i++) {
    const x = (i + 0.5) / grid;
    const w = Math.exp(betaLogPdf(x, post.a, post.b));
    const ev = evCall(x, pot, bet);
    wsum += w; eMax += w * Math.max(ev, 0); eLin += w * ev;
  }
  return eMax / wsum - Math.max(eLin / wsum, 0);
}

/** Expected loss of the Bayes rule vs the raw-frequency rule after n showdowns (Monte Carlo, seeded). */
export function regretCurve(trueBeta: number, pot: number, bet: number, ns: number[], prior: BetaDist, reps = 3000, seed = 1) {
  const r = rng(seed);
  const best = Math.max(evCall(trueBeta, pot, bet), 0);
  const thr = price(pot, bet);
  const evTrue = evCall(trueBeta, pot, bet);
  return ns.map((n) => {
    let lb = 0, lm = 0;
    for (let k = 0; k < reps; k++) {
      let x = 0;
      for (let i = 0; i < n; i++) if (r() < trueBeta) x += 1;
      const pm = (prior.a + x) / (prior.a + prior.b + n);
      const ml = n > 0 ? x / n : 0.5;
      lb += best - (pm > thr ? evTrue : 0);
      lm += best - (ml > thr ? evTrue : 0);
    }
    return { n, bayes: lb / reps, mle: lm / reps };
  });
}
