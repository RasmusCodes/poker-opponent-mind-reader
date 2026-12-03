import React from "react";
import { Row, load, pct } from "../data";
import { Card, Legend, Loading, Panel, Plot, Select, Slider, useData } from "../components/ui";
import { STATE_LABELS } from "../theme";
import { ACTIONS, Decision, filterHMM } from "../engine/contextual";
import { stickyMatrix } from "../engine/hmm";
import { LabData } from "./lab";

interface Hand { id: string; source: string; players: string[]; stacks: number[]; hole: Record<string, string[]>; board: string[];
  events: any[][]; decisions: Row[]; net?: number[]; file?: string }
interface ReplayData { synthetic: Record<string, Hand[]>; pluribus: Hand[]; note: string }

const STREETS = ["Preflop", "Flop", "Turn", "River"];
const BUCKET = ["weak", "medium", "strong"];

export function Replay() {
  const r = useData<ReplayData>(() => load<ReplayData>("replay.json"));
  const lab = useData<LabData>(() => load<LabData>("lab.json"));
  if (!r.data || !lab.data) return <Loading error={r.error ?? lab.error} />;
  return <ReplayInner d={r.data} lab={lab.data} />;
}

function ReplayInner({ d, lab }: { d: ReplayData; lab: LabData }) {
  const sources: [string, string][] = [...Object.keys(d.synthetic).map((k): [string, string] => [k, `Synthetic: baseline hero vs ${k.replace(/_/g, " ")}`]),
    ["pluribus", "Pluribus vs professionals (all cards known)"]];
  const [src, setSrc] = React.useState(sources[0][0]);
  const [hi, setHi] = React.useState(0);
  const [step, setStep] = React.useState(0);
  const hands: Hand[] = src === "pluribus" ? d.pluribus : d.synthetic[src];
  const hand = hands[Math.min(hi, hands.length - 1)];
  const K = lab.states.length;

  // filter the whole synthetic session (villain decisions only) once per source
  const session = React.useMemo(() => {
    if (src === "pluribus") return null;
    const decs: Decision[] = [];
    const index: number[][] = [];
    hands.forEach((h, k) => {
      const ids: number[] = [];
      h.decisions.forEach((x) => {
        if (x.player !== "villain") { ids.push(-1); return; }
        ids.push(decs.length);
        decs.push({ hand: k, leaf: x.leaf, action: x.action, family: x.family, bucket: h.events.some((e) => e[0] === "show") ? x.bucket : -1, state: x.state });
      });
      index.push(ids);
    });
    const out = filterHMM({ pi: new Array<number>(K).fill(1 / K), A: stickyMatrix(K, 150), theta: lab.theta_true, phi: lab.phi_true }, lab.tree, decs);
    const stepOfHand = new Map<number, number>();
    out.steps.forEach((s, i) => stepOfHand.set(s.hand, i));
    return { out, index, stepOfHand };
  }, [src]);

  // reconstruct the table up to `step` events
  const ev = hand.events;
  const n = hand.players.length;
  const contrib = new Array<number>(n).fill(0);
  const streetC = new Array<number>(n).fill(0);
  if (n === 2) { streetC[0] = 0.5; streetC[1] = 1; } else { streetC[0] = 0.5; streetC[1] = 1; }
  const folded = new Set<number>();
  let board: string[] = [];
  let street = 0;
  let actIdx = -1;
  let current = -1;
  const lines: { text: string; dec: number }[] = [];
  let decCounter = -1;
  for (let i = 0; i < Math.min(step, ev.length); i++) {
    const e = ev[i];
    if (e[0] === "board") {
      board = board.concat(e[1] as string[]);
      for (let k = 0; k < n; k++) { contrib[k] += streetC[k]; streetC[k] = 0; }
      street += 1;
      lines.push({ text: `— ${STREETS[Math.min(street, 3)]}: ${(e[1] as string[]).join(" ")}`, dec: -1 });
    } else if (e[0] === "act") {
      const seat = e[1] as number, kind = e[2] as string, to = e[3] as number;
      decCounter += 1;
      const dd = hand.decisions[decCounter];
      const name = hand.players[seat];
      let text = "";
      if (kind === "f") { folded.add(seat); text = `${name} folds`; }
      else if (kind === "cc") {
        const need = Math.max(...streetC) - streetC[seat];
        text = need > 1e-9 ? `${name} calls ${need.toFixed(1)}` : `${name} checks`;
        streetC[seat] += need;
      } else { text = `${name} ${Math.max(...streetC) > 1e-9 ? "raises" : "bets"} to ${to.toFixed(1)}`; streetC[seat] = to; }
      lines.push({ text, dec: decCounter });
      actIdx = seat;
      current = decCounter;
      void dd;
    } else if (e[0] === "show") {
      lines.push({ text: `${hand.players[e[1] as number]} shows ${(e[2] as string[]).join(" ")}`, dec: -1 });
    }
  }
  const pot = contrib.reduce((a, b) => a + b, 0) + streetC.reduce((a, b) => a + b, 0);
  const dec = current >= 0 ? hand.decisions[current] : null;
  const fIdx = session && current >= 0 ? session.index[hi][current] : -1;
  const pred = session && fIdx >= 0 ? session.out.pred[fIdx] : null;
  const stepNo = session ? session.stepOfHand.get(hi) : undefined;
  const prior = session && stepNo !== undefined ? session.out.steps[stepNo].prior : null;
  const trueState = dec && dec.state !== undefined && dec.state !== null ? (dec.state as number) : null;

  React.useEffect(() => { setStep(0); }, [hi, src]);

  return (
    <div>
      <h2>Hand replay</h2>
      <p className="lede">Step through a hand. In synthetic sessions the filter's belief about the opponent's hidden state is shown before each
        hand, with its predicted distribution for each opponent action next to the true one. In Pluribus hands every hole card is known,
        so each bet can be labelled by the strength of the hand behind it.</p>
      <div className="controls">
        <Select label="Source" value={src} options={sources} onChange={(v) => { setSrc(v); setHi(0); }} />
        <Slider label="Hand" min={0} max={hands.length - 1} step={1} value={Math.min(hi, hands.length - 1)} onChange={setHi} show={(v) => `${v + 1} of ${hands.length}`} />
        <Slider label="Step" min={0} max={ev.length} step={1} value={step} onChange={setStep} show={(v) => `${v} of ${ev.length} events`} />
        <button className="btn ghost" onClick={() => setStep(Math.max(0, step - 1))}>◀ back</button>
        <button className="btn" onClick={() => setStep(Math.min(ev.length, step + 1))}>next ▶</button>
      </div>
      <div className="grid g2">
        <div className="felt">
          <div className="seats">
            {hand.players.map((p, k) => (
              <div key={k} className={"seat" + (actIdx === k ? " act" : "") + (folded.has(k) ? " out" : "")}>
                <div className="nm">{p}{n === 2 ? (k === 0 ? " · BTN/SB" : " · BB") : ""}</div>
                <div className="cards" style={{ margin: "4px 0" }}>{(hand.hole[String(k)] ?? [null, null]).map((c, j) => <Card key={j} c={c} />)}</div>
                <div className="ps">stack {hand.stacks[k].toFixed(1)} bb · in {(contrib[k] + streetC[k]).toFixed(1)}</div>
              </div>
            ))}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div className="cards">{[0, 1, 2, 3, 4].map((i) => <Card key={i} c={board[i] ?? null} />)}</div>
            <div className="kpi"><span className="l">pot</span><span className="v">{pot.toFixed(1)} bb</span></div>
          </div>
          {hand.net && step >= ev.length && <div className="ps">Result: {hand.players.map((p, k) => `${p} ${hand.net![k] >= 0 ? "+" : ""}${hand.net![k].toFixed(1)} bb`).join(" · ")}</div>}
        </div>
        <div className="log">
          {lines.length === 0 && <div className="ps">Press next ▶ to deal.</div>}
          {lines.map((l, i) => <div key={i} className={l.dec === current && l.dec >= 0 ? "cur" : ""}>{l.text}</div>)}
        </div>
      </div>
      {dec && (
        <div className="grid g2" style={{ marginTop: 14 }}>
          <Panel title={`Decision: ${dec.player} · ${STREETS[dec.street]} · ${ACTIONS[dec.action]}`} sub={`Situation: ${dec.path}`}>
            {src === "pluribus" ? (
              <div>
                <p>Hand strength at this point (made-hand percentile vs random holdings): <b>{pct(dec.pct)}</b> → <b>{dec.bucket >= 0 ? BUCKET[dec.bucket] : "unknown"}</b>.</p>
                {[3, 4, 5].includes(dec.action) && dec.street > 0 && <p>This {ACTIONS[dec.action]} is a <b>{dec.bucket === 0 ? "bluff or semi-bluff (weak made hand)" : dec.bucket === 2 ? "value bet (strong hand)" : "medium-strength bet"}</b>.</p>}
              </div>
            ) : dec.player === "villain" && pred ? (
              <Plot height={220} deps={[hi, current]} data={(c) => [
                { type: "bar", name: "model predicted", x: ACTIONS, y: pred, marker: { color: c.series[0] } },
                { type: "bar", name: "true probability", x: ACTIONS, y: (dec.truth as number[]) ?? [], marker: { color: c.series[1] } },
              ]} layout={(c) => ({ barmode: "group", yaxis: { range: [0, 1] }, margin: { l: 36, r: 8, t: 6, b: 30 },
                annotations: [{ x: ACTIONS[dec.action], y: 1, yref: "paper", text: "taken", showarrow: true, arrowhead: 2, ax: 0, ay: -18, font: { color: c.ink } }] })} />
            ) : <p className="ps">The hero's own decision (baseline strategy). Opponent decisions show the model's prediction.</p>}
            {src !== "pluribus" && dec.player === "villain" && <Legend items={[["model predicted", "var(--s1)"], ["true probability", "var(--s2)"]]} />}
          </Panel>
          {prior && (
            <Panel title="Belief about the opponent before this hand" sub={trueState !== null ? `True hidden state this hand: ${STATE_LABELS[trueState]}` : ""}>
              <Plot height={220} deps={[hi, src]} data={(c) => [{ type: "bar", x: STATE_LABELS.slice(0, K), y: prior, marker: { color: STATE_LABELS.slice(0, K).map((_, k) => c.series[k]) },
                hovertemplate: "%{x}: %{y:.2f}<extra></extra>" }]} layout={() => ({ yaxis: { range: [0, 1], title: { text: "probability" } }, margin: { l: 44, r: 8, t: 6, b: 60 } })} />
            </Panel>
          )}
        </div>
      )}
      <p className="note">{d.note}{hand.file ? ` Source file: ${hand.file}.` : ""}</p>
    </div>
  );
}
