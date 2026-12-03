// Parity of the TypeScript engine with the Python engine (golden values from scripts/make_golden.py).
// Run: python scripts/build_web.py --test
import { betaincReg, betaPpf, digamma, lgamma } from "../src/engine/special";
import { baumWelchStep, posteriors, viterbi } from "../src/engine/hmm";
import { Decision, filterHMM, runStatic } from "../src/engine/contextual";
import { bayesCall, evpi } from "../src/engine/river";

declare const __GOLDEN: any;
declare const __RESULTS: { name: string; ok: boolean; detail?: string }[];

function check(name: string, got: number[], want: number[], tol: number): void {
  let worst = 0;
  for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(got[i] - want[i]) / Math.max(1, Math.abs(want[i])));
  __RESULTS.push({ name, ok: got.length === want.length && worst <= tol, detail: `worst relative error ${worst.toExponential(2)} (tol ${tol})` });
}
const flat = (m: number[][]): number[] => m.reduce((acc: number[], r) => acc.concat(r), []);

const G = __GOLDEN;
check("lgamma (Lanczos vs C library)", G.lgamma.map((r: number[]) => lgamma(r[0])), G.lgamma.map((r: number[]) => r[1]), 1e-12);
check("digamma", G.digamma.map((r: number[]) => digamma(r[0])), G.digamma.map((r: number[]) => r[1]), 1e-12);
check("incomplete beta", G.betainc.map((r: number[]) => betaincReg(r[0], r[1], r[2])), G.betainc.map((r: number[]) => r[3]), 1e-10);
check("beta quantile", G.betappf.map((r: number[]) => betaPpf(r[2], r[0], r[1])), G.betappf.map((r: number[]) => r[3]), 1e-8);

const H = G.hmm;
const P = posteriors(H.pi, H.A, H.B);
check("forward-backward gamma", flat(P.gamma), flat(H.gamma), 1e-12);
check("forward-backward xi sums", flat(P.xiSum), flat(H.xi), 1e-11);
check("log-likelihood", [P.loglik], [H.loglik], 1e-12);
const V = viterbi(H.pi, H.A, H.B);
check("viterbi path", V.path, H.path, 0);
check("viterbi log-probability", [V.logprob], [H.best], 1e-12);

const BW = G.baum_welch;
const step = baumWelchStep(BW.init.pi, BW.init.A, BW.init.E, BW.obs);
check("Baum-Welch log-likelihood", [step.loglik], [BW.loglik], 1e-12);
check("Baum-Welch update", [...step.pi, ...flat(step.A), ...flat(step.E)], [...BW.pi, ...flat(BW.A), ...flat(BW.E)], 1e-10);

const CX = G.contextual;
const decs: Decision[] = CX.decisions;
const F = filterHMM(CX.hmm, CX.tree, decs, true);
check("contextual HMM filter predictions", flat(F.pred), flat(CX.pred), 1e-10);
check("contextual HMM filtered states", flat(F.steps.map((s) => s.post)), flat(CX.post), 1e-10);
for (const lam of ["1.0", "0.9"]) {
  const S = runStatic(CX.tree, CX.theta_pop, decs, 8, Number(lam));
  check(`static hierarchical model (lambda ${lam})`, flat(S.pred), flat(CX.static[lam]), 1e-10);
}

const R = G.river;
const bc = bayesCall({ a: R.a, b: R.b }, R.pot, R.bet);
check("river game: Bayes call", [bc.mean, bc.threshold, bc.ev, bc.pAbove], [R.posterior_mean, R.threshold, R.ev_call, R.p_beta_above_threshold], 1e-9);
check("river game: EVPI", [evpi({ a: R.a, b: R.b }, R.pot, R.bet)], [R.evpi], 1e-9);
