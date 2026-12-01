// Synthetic opponent sessions in the browser: a hidden state chain over behavioural states, each hand drawn from
// that state's library of recorded hands (exported from the Python card-level simulator).
import { Decision } from "./contextual";

/** mulberry32: a small, fast, seeded PRNG (32-bit state). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A library hand: [leaf, action, family, bucket, showdown(0/1)] per decision. */
export type LibHand = number[][];

export interface SessionSpec {
  states: number[];        // indices into the state list
  duration: number;        // mean hands per regime (Infinity = never switches)
  hands: number;
  seed: number;
  revealAll?: boolean;     // reveal every strength bucket (as in the Pluribus logs) instead of showdowns only
}

export interface Session { decisions: Decision[]; stateByHand: number[] }

export function sampleSession(libraries: LibHand[][], spec: SessionSpec): Session {
  const r = rng(spec.seed);
  const K = spec.states.length;
  let s = Math.floor(r() * K);
  const decisions: Decision[] = [];
  const stateByHand: number[] = [];
  const stay = isFinite(spec.duration) ? 1 - 1 / spec.duration : 1;
  for (let h = 0; h < spec.hands; h++) {
    if (h > 0 && K > 1 && r() > stay) {
      let nxt = Math.floor(r() * (K - 1));
      if (nxt >= s) nxt += 1;
      s = nxt;
    }
    const st = spec.states[s];
    stateByHand.push(st);
    const lib = libraries[st];
    const hand = lib[Math.floor(r() * lib.length)];
    for (const [leaf, action, family, bucket, showdown] of hand) {
      decisions.push({ hand: h, leaf, action, family, bucket: spec.revealAll || showdown ? bucket : -1, state: st });
    }
  }
  return { decisions, stateByHand };
}
