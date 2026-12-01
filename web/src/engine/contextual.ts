// Online opponent models over the situation tree (ports of PlayerContextModel and ContextualHMM.filter).

export interface Tree { keys: string[]; parent: number[]; family: number[]; legal: number[][] }

export interface Decision {
  hand: number;      // hand index within the session
  leaf: number;      // context cell id
  action: number;    // 0 fold, 1 check, 2 call, 3 bet small, 4 bet large, 5 raise
  family: number;
  bucket: number;    // strength bucket revealed at showdown (-1 = not shown)
  state?: number;    // true hidden state (synthetic data only)
}

export const ACTIONS = ["fold", "check", "call", "bet small", "bet large", "raise"];
export const FAMILIES = ["preflop, unraised", "preflop, option", "preflop, facing raise", "postflop, checked to", "postflop, facing bet"];

export function pathOf(tree: Tree, cell: number): number[] {
  const out = [cell];
  while (tree.parent[out[out.length - 1]] >= 0) out.push(tree.parent[out[out.length - 1]]);
  return out.reverse();
}

const normLegal = (v: number[], legal: number[]): number[] => {
  const w = v.map((x, i) => (legal[i] ? x : 0));
  const s = w.reduce((a, b) => a + b, 0);
  return s > 0 ? w.map((x) => x / s) : legal.map((l) => l / legal.reduce((a, b) => a + b, 0));
};

/** Hierarchical Dirichlet per player with optional forgetting; prior mean at each cell = population there. */
export class StaticModel {
  private counts = new Map<number, number[]>();
  private stamp = new Map<number, number>();
  private hand = 0;
  private paths: number[][];
  constructor(private tree: Tree, private thetaPop: number[][], public kappa = 8, public lambda = 1) {
    this.paths = tree.keys.map((_, c) => pathOf(tree, c));
  }
  startHand(): void { this.hand += 1; }
  private cell(c: number): number[] {
    let v = this.counts.get(c);
    if (!v) { v = [0, 0, 0, 0, 0, 0]; this.counts.set(c, v); this.stamp.set(c, this.hand); return v; }
    if (this.lambda < 1) {
      const gap = this.hand - (this.stamp.get(c) ?? this.hand);
      if (gap > 0) { const f = Math.pow(this.lambda, gap); for (let i = 0; i < 6; i++) v[i] *= f; this.stamp.set(c, this.hand); }
    }
    return v;
  }
  predict(leaf: number): number[] {
    let prev: number[] = [];
    for (const c of this.paths[leaf]) {
      const n = this.cell(c);
      const legal = this.tree.legal[this.tree.family[c]];
      prev = normLegal(n.map((x, i) => x + this.kappa * this.thetaPop[c][i]), legal);
    }
    return prev;
  }
  /** Counts at a cell (including its descendants), for credible intervals. */
  countsAt(c: number): number[] { return this.cell(c).slice(); }
  observe(leaf: number, action: number): void {
    for (const c of this.paths[leaf]) this.cell(c)[action] += 1;
  }
}

export interface HMMTables { pi: number[]; A: number[][]; theta: number[][][]; phi?: number[][][] }

const GROUP: number[][] = [[-1, -1, 1, -1, -1, 0], [-1, -1, -1, -1, -1, 0], [-1, -1, 1, -1, -1, 0],
  [-1, 4, -1, 2, 2, -1], [-1, -1, 3, -1, -1, 2]];
export const actionGroup = (family: number, action: number): number => GROUP[family][action];

export interface FilterStep { hand: number; prior: number[]; post: number[] }
export interface FilterOutput { pred: number[][]; steps: FilterStep[]; logloss: number[] }

/** Causal filtering: belief before each decision comes only from earlier decisions; showdown cards update the
 * belief when the hand ends; between hands the belief moves through A. */
export function filterHMM(m: HMMTables, tree: Tree, decisions: Decision[], useStrength = true): FilterOutput {
  const K = m.pi.length;
  const pred: number[][] = [];
  const steps: FilterStep[] = [];
  const logloss: number[] = [];
  let belief = m.pi.slice();
  let i = 0;
  while (i < decisions.length) {
    const h = decisions[i].hand;
    const prior = belief.slice();
    let post = belief.slice();
    let j = i;
    while (j < decisions.length && decisions[j].hand === h) {
      const d = decisions[j];
      const legal = tree.legal[d.family];
      const p = new Array<number>(6).fill(0);
      for (let k = 0; k < K; k++) for (let a = 0; a < 6; a++) p[a] += post[k] * m.theta[k][d.leaf][a];
      const pn = normLegal(p, legal);
      pred.push(pn);
      logloss.push(-Math.log(Math.max(pn[d.action], 1e-12)));
      post = post.map((b, k) => b * m.theta[k][d.leaf][d.action]);
      const s = post.reduce((a, b) => a + b, 0);
      post = post.map((b) => b / s);
      j += 1;
    }
    if (useStrength && m.phi) {
      for (let q = i; q < j; q++) {
        const d = decisions[q];
        const g = actionGroup(d.family, d.action);
        if (d.bucket >= 0 && g >= 0) {
          post = post.map((b, k) => b * m.phi![k][g][d.bucket]);
          const s = post.reduce((a, b) => a + b, 0);
          post = post.map((b) => b / s);
        }
      }
    }
    steps.push({ hand: h, prior, post });
    belief = new Array<number>(K).fill(0);
    for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) belief[b] += post[a] * m.A[a][b];
    i = j;
  }
  return { pred, steps, logloss };
}

/** Run the static model over a session and return causal predictions and per-decision log-loss. */
export function runStatic(tree: Tree, thetaPop: number[][], decisions: Decision[], kappa: number, lambda: number) {
  const m = new StaticModel(tree, thetaPop, kappa, lambda);
  const pred: number[][] = [], logloss: number[] = [];
  let hand = -1;
  for (const d of decisions) {
    if (d.hand !== hand) { m.startHand(); hand = d.hand; }
    const p = normLegal(m.predict(d.leaf), tree.legal[d.family]);
    pred.push(p);
    logloss.push(-Math.log(Math.max(p[d.action], 1e-12)));
    m.observe(d.leaf, d.action);
  }
  return { pred, logloss, model: m };
}
