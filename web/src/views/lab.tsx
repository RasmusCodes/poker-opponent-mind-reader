import React from "react";
import { load, pct, fmt } from "../data";
import { Legend, Loading, Panel, Plot, Select, Slider, TableView, useData } from "../components/ui";
import { STATE_LABELS } from "../theme";
import { ACTIONS, Decision, FAMILIES, Tree, filterHMM, pathOf, runStatic } from "../engine/contextual";
import { LibHand, sampleSession } from "../engine/sampler";
import { stickyMatrix } from "../engine/hmm";
import { betaInterval, betaPdfGrid, dirichletSummary } from "../engine/beta";

export interface LabData {
  states: string[]; tree: Tree; theta_true: number[][][]; phi_true: number[][][]; theta_pop: number[][];
  hmm: { pi: number[]; A: number[][]; theta: number[][][]; phi: number[][][]; labels: string[] };
  libraries: LibHand[][]; profiles: Record<string, { states: number[]; duration: number | null }>;
}

const PRETTY: Record<string, string> = {
  bluff_value_switcher: "Bluff-heavy ↔ value-heavy (150 hands)", slow_switcher: "Tight ↔ aggressive ↔ loose (300 hands)",
  fast_switcher: "Four styles, fast switching (40 hands)", chameleon: "Chameleon: seven styles (60 hands)",
};
const TENDENCIES: { label: string; key: string; actions: number[] }[] = [
  { label: "Raises first in preflop", key: "PRE_UNRAISED|preflop|first_in", actions: [5] },
  { label: "Folds to an open raise", key: "PRE_FACING_RAISE|preflop|vs_open", actions: [0] },
  { label: "Bets the flop when checked to", key: "POST_UNOPENED|flop", actions: [3, 4] },
  { label: "Folds to a flop bet", key: "POST_FACING|flop", actions: [0] },
  { label: "Raises a postflop bet", key: "POST_FACING", actions: [5] },
  { label: "Bets the river when checked to", key: "POST_UNOPENED|river", actions: [3, 4] },
];

export function Lab() {
  const { data, error } = useData<LabData>(() => load<LabData>("lab.json"));
  return data ? <LabInner d={data} /> : <Loading error={error} />;
}

function cumMean(loss: number[], hands: number[], nHands: number): number[] {
  const sum = new Array<number>(nHands).fill(0), cnt = new Array<number>(nHands).fill(0);
  loss.forEach((l, i) => { sum[hands[i]] += l; cnt[hands[i]] += 1; });
  const out: number[] = [];
  let s = 0, c = 0;
  for (let h = 0; h < nHands; h++) { s += sum[h]; c += cnt[h]; out.push(c ? s / c : NaN); }
  return out;
}

function LabInner({ d }: { d: LabData }) {
  const K = d.states.length;
  const profileOptions: [string, string][] = [
    ...Object.keys(d.profiles).filter((k) => !k.startsWith("stationary") && k !== "exploiter").map((k): [string, string] => [k, PRETTY[k] ?? k]),
    ...Object.keys(d.profiles).filter((k) => k.startsWith("stationary")).map((k): [string, string] => [k, `Always ${k.replace("stationary_", "").replace("_", "-")}`]),
    ["custom", "Custom: choose states below"],
  ];
  const [profile, setProfile] = React.useState("bluff_value_switcher");
  const [custom, setCustom] = React.useState<number[]>([0, 2]);
  const [durLog, setDurLog] = React.useState(2);
  const [hands, setHands] = React.useState(600);
  const [seed, setSeed] = React.useState(7);
  const [beliefLog, setBeliefLog] = React.useState(2);
  const [kappa, setKappa] = React.useState(8);
  const [lambda, setLambda] = React.useState(0.98);
  const [reveal, setReveal] = React.useState(false);
  const [view, setView] = React.useState("hypotheses");
  const [tend, setTend] = React.useState(3);
  const [cursor, setCursor] = React.useState(599);

  const spec = profile === "custom"
    ? { states: custom.length ? custom : [0], duration: durLog >= 3.45 ? Infinity : Math.pow(10, durLog) }
    : { states: d.profiles[profile].states, duration: d.profiles[profile].duration ?? Infinity };
  const session = React.useMemo(() => sampleSession(d.libraries, { ...spec, hands, seed, revealAll: reveal }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [profile, custom.join(","), durLog, hands, seed, reveal]);
  const decs: Decision[] = session.decisions;
  const handIdx = decs.map((x) => x.hand);
  const beliefDur = beliefLog >= 3.45 ? Infinity : Math.pow(10, beliefLog);

  const hyp = React.useMemo(() => filterHMM({ pi: new Array<number>(K).fill(1 / K), A: stickyMatrix(K, beliefDur), theta: d.theta_true, phi: d.phi_true },
    d.tree, decs), [session, beliefDur]);
  const learned = React.useMemo(() => filterHMM(d.hmm, d.tree, decs), [session]);
  const stat = React.useMemo(() => runStatic(d.tree, d.theta_pop, decs, kappa, 1), [session, kappa]);
  const forg = React.useMemo(() => runStatic(d.tree, d.theta_pop, decs, kappa, lambda), [session, kappa, lambda]);
  const popLoss = decs.map((x) => {
    const leg = d.tree.legal[x.family];
    const p = d.theta_pop[x.leaf].map((v, i) => (leg[i] ? v : 0));
    const s = p.reduce((a, b) => a + b, 0);
    return -Math.log(Math.max(p[x.action] / s, 1e-12));
  });
  const oracleLoss = decs.map((x) => {
    const leg = d.tree.legal[x.family];
    const p = d.theta_true[x.state ?? 0][x.leaf].map((v, i) => (leg[i] ? v : 0));
    const s = p.reduce((a, b) => a + b, 0);
    return -Math.log(Math.max(p[x.action] / s, 1e-12));
  });
  const race: [string, number[]][] = [
    ["Population only", cumMean(popLoss, handIdx, hands)],
    [`Static (κ = ${kappa})`, cumMean(stat.logloss, handIdx, hands)],
    [`Forgetting (λ = ${lambda})`, cumMean(forg.logloss, handIdx, hands)],
    ["Learned 6-state HMM", cumMean(learned.logloss, handIdx, hands)],
    ["8 named hypotheses (filter)", cumMean(hyp.logloss, handIdx, hands)],
    ["Oracle: true state known", cumMean(oracleLoss, handIdx, hands)],
  ];

  // state accuracy of the hypothesis filter
  const stepsH = hyp.steps;
  const truthByHand = session.stateByHand;
  let hits = 0, onTruth = 0;
  stepsH.forEach((s) => {
    const arg = s.post.indexOf(Math.max(...s.post));
    if (arg === truthByHand[s.hand]) hits += 1;
    onTruth += s.post[truthByHand[s.hand]];
  });
  const shown = view === "hypotheses" ? stepsH : learned.steps;
  const labels = view === "hypotheses" ? STATE_LABELS.slice(0, K) : d.hmm.labels;

  // tendency posterior from the static model's counts up to the cursor hand
  const T = TENDENCIES[tend];
  const cell = d.tree.keys.indexOf(T.key);
  const cur = Math.min(cursor, hands - 1);
  let yes = 0, tot = 0;
  const pathHas = new Map<number, boolean>();
  for (const x of decs) {
    if (x.hand > cur) break;
    let has = pathHas.get(x.leaf);
    if (has === undefined) { has = pathOf(d.tree, x.leaf).includes(cell); pathHas.set(x.leaf, has); }
    if (has) { tot += 1; if (T.actions.includes(x.action)) yes += 1; }
  }
  const m0 = cell >= 0 ? T.actions.reduce((s, a) => s + d.theta_pop[cell][a], 0) : 0.5;
  const post = { a: kappa * m0 + yes, b: kappa * (1 - m0) + (tot - yes) };
  const ci = betaInterval(post, 0.9);
  const grid = betaPdfGrid(post, 301);
  const prior = betaPdfGrid({ a: kappa * m0, b: kappa * (1 - m0) }, 301);
  const statesInSession = Array.from(new Set(truthByHand));

  // action frequencies by family with Dirichlet intervals (uniform prior over the family's legal actions)
  const famRows = FAMILIES.map((name, f) => {
    const counts = new Array<number>(6).fill(0);
    decs.forEach((x) => { if (x.family === f) counts[x.action] += 1; });
    const legal = d.tree.legal[f];
    const alpha = counts.map((c, i) => (legal[i] ? c + 1 : 0)).filter((_, i) => legal[i]);
    const acts = ACTIONS.filter((_, i) => legal[i]);
    const s = dirichletSummary(alpha, 0.9);
    return { name, acts, ...s, n: counts.reduce((a, b) => a + b, 0) };
  });

  // aggression by street and response to bet sizes, read from each decision's situation path
  const parts = (leaf: number) => d.tree.keys[leaf].split("|");
  const STREETS = ["preflop", "flop", "turn", "river"];
  const aggr = STREETS.map((sn) => {
    let k = 0, n = 0;
    decs.forEach((x) => {
      const legal = d.tree.legal[x.family];
      if (parts(x.leaf)[1] !== sn || !(legal[3] || legal[4] || legal[5])) return;
      n += 1;
      if (x.action >= 3) k += 1;
    });
    const [lo, hi] = betaInterval({ a: 1 + k, b: 1 + n - k }, 0.9);
    return { street: sn, k, n, mean: (1 + k) / (2 + n), lo, hi };
  });
  const SIZES = ["small", "medium", "large", "over"];
  const sizeRows = SIZES.map((sz) => {
    const c = [0, 0, 0];
    decs.forEach((x) => {
      if (x.family !== 4) return;
      const pr = parts(x.leaf)[2] ?? "";
      if (!pr.endsWith(`_${sz}`)) return;
      c[x.action === 0 ? 0 : x.action === 2 ? 1 : 2] += 1;
    });
    return { size: sz, n: c[0] + c[1] + c[2], ...dirichletSummary(c.map((v) => v + 1), 0.9) };
  });

  return (
    <div>
      <h2>Opponent lab: watch the model read a simulated opponent</h2>
      <p className="lede">
        A synthetic opponent switches between behavioural states (or never does). Each hand is drawn from that state's library of
        hands played on the card-level table, so the hidden state behind every action is known. The filter below updates the
        probability of eight named hypotheses after every action and every showdown; the race compares how well each model
        predicts the next action.
      </p>
      <div className="controls">
        <Select label="Opponent" value={profile} options={profileOptions} onChange={setProfile} />
        {profile === "custom" && (
          <div className="ctl"><label>States</label><div className="chips">
            {STATE_LABELS.slice(0, K).map((s, i) => (
              <span key={s} className={"chip" + (custom.includes(i) ? " on" : "")} onClick={() => setCustom(custom.includes(i) ? custom.filter((x) => x !== i) : [...custom, i].slice(-3))}>{s}</span>
            ))}</div></div>
        )}
        {profile === "custom" && <Slider label="Regime length" min={1} max={3.5} step={0.05} value={durLog} onChange={setDurLog} show={(v) => (v >= 3.45 ? "never switches" : `${Math.round(Math.pow(10, v))} hands`)} />}
        <Slider label="Hands" min={100} max={2000} step={50} value={hands} onChange={(v) => { setHands(v); setCursor(v - 1); }} />
        <Slider label="Seed" min={1} max={99} step={1} value={seed} onChange={setSeed} />
        <Select label="Strength revealed" value={reveal ? "all" : "showdown"} options={[["showdown", "at showdown (real HUD)"], ["all", "always (Pluribus logs)"]]} onChange={(v) => setReveal(v === "all")} />
      </div>
      <div className="controls">
        <Slider label="Filter's belief: regimes last" min={1} max={3.5} step={0.05} value={beliefLog} onChange={setBeliefLog} show={(v) => (v >= 3.45 ? "forever (no switching)" : `${Math.round(Math.pow(10, v))} hands`)} />
        <Slider label="Static prior strength κ" min={1} max={64} step={1} value={kappa} onChange={setKappa} />
        <Slider label="Forgetting λ per hand" min={0.8} max={0.999} step={0.001} value={lambda} onChange={setLambda} show={(v) => `${v.toFixed(3)} (memory ≈ ${Math.round(1 / (1 - v))} hands)`} />
      </div>

      <div className="grid g4">
        <div className="panel kpi"><span className="l">Hands, decisions</span><span className="v">{hands} · {decs.length}</span></div>
        <div className="panel kpi"><span className="l">Most likely state = truth</span><span className="v">{pct(hits / stepsH.length)}</span><span className="ps">after each hand, 8 hypotheses</span></div>
        <div className="panel kpi"><span className="l">Mean probability on truth</span><span className="v">{pct(onTruth / stepsH.length)}</span><span className="ps">chance level {pct(1 / K)}</span></div>
        <div className="panel kpi"><span className="l">Log-loss at the end</span><span className="v">{fmt(race[4][1][hands - 1], 3)}</span><span className="ps">filter · static {fmt(race[1][1][hands - 1], 3)} · oracle {fmt(race[5][1][hands - 1], 3)}</span></div>
      </div>

      <div className="panel" style={{ marginTop: 14 }}>
        <div className="ph"><span className="pt">Hidden-state probability timeline</span>
          <div className="chips">
            <span className={"chip" + (view === "hypotheses" ? " on" : "")} onClick={() => setView("hypotheses")}>8 named hypotheses</span>
            <span className={"chip" + (view === "learned" ? " on" : "")} onClick={() => setView("learned")}>learned 6-state HMM</span>
          </div></div>
        <div className="ps">Top strip: the true state of each hand. Below: the model's probability of each state after the hand (filtered, using only what was seen so far).</div>
        <Plot height={46} deps={[session]} data={(c) => [{
          type: "heatmap", z: [truthByHand], x: truthByHand.map((_, i) => i + 1), zmin: -0.5, zmax: K - 0.5, showscale: false,
          colorscale: Array.from({ length: K }, (_, i) => [[i / K, c.series[i]], [(i + 1) / K, c.series[i]]]).flat(),
          text: [truthByHand.map((s) => STATE_LABELS[s])], hovertemplate: "hand %{x}: %{text}<extra></extra>",
        }]} layout={() => ({ margin: { l: 52, r: 14, t: 0, b: 0 }, xaxis: { visible: false }, yaxis: { visible: false } })} />
        <Plot height={280} deps={[session, beliefDur, view]} data={(c) => labels.map((lab, k) => ({
          type: "scatter", mode: "lines", stackgroup: "one", name: lab, x: shown.map((s) => s.hand + 1), y: shown.map((s) => s.post[k]),
          line: { width: 0.5, color: c.series[k % 8] }, fillcolor: c.series[k % 8], hovertemplate: `${lab}: %{y:.2f}<extra></extra>`,
        }))} layout={() => ({ yaxis: { range: [0, 1], title: { text: "P(state | actions so far)" } }, xaxis: { title: { text: "hand" } }, hovermode: "x unified" })} />
        <Legend items={labels.map((l, k) => [l, `var(--s${(k % 8) + 1})`] as [string, string])} />
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title="Which model predicts the next action best?" sub="Cumulative mean log-loss (nats per decision, lower is better). The oracle knows the true state but not the cards.">
          <Plot height={300} deps={[session, kappa, lambda, beliefDur]} data={(c) => race.map(([name, ys], i) => ({
            type: "scatter", mode: "lines", name, x: ys.map((_, h) => h + 1), y: ys, line: { width: 2, color: c.series[i], dash: i === 5 ? "dot" : "solid" },
            hovertemplate: `${name}: %{y:.3f}<extra></extra>`,
          }))} layout={() => ({ yaxis: { title: { text: "mean log-loss so far" } }, xaxis: { title: { text: "hand" }, range: [Math.min(20, hands), hands] }, hovermode: "x unified" })} />
          <Legend items={race.map(([name], i) => [name, `var(--s${i + 1})`] as [string, string])} />
          <TableView rows={race.map(([name, ys]) => ({ model: name, after_50: ys[Math.min(49, hands - 1)], after_200: ys[Math.min(199, hands - 1)], final: ys[hands - 1] }))}
            cols={[{ key: "model", label: "model" }, { key: "after_50", label: "after 50 hands", num: true }, { key: "after_200", label: "after 200", num: true }, { key: "final", label: "final", num: true }]} />
        </Panel>
        <Panel title="Posterior of one tendency" sub="Beta posterior from the static model's counts at this situation (all finer situations included), prior = pool × κ.">
          <div className="controls" style={{ paddingTop: 0 }}>
            <Select label="Tendency" value={String(tend)} options={TENDENCIES.map((t, i): [string, string] => [String(i), t.label])} onChange={(v) => setTend(Number(v))} />
            <Slider label="After hand" min={0} max={hands - 1} step={1} value={cur} onChange={setCursor} show={(v) => `${v + 1} (${tot} opportunities, ${yes} yes)`} />
          </div>
          <Plot height={240} deps={[session, tend, cur, kappa]} data={(c) => [
            { type: "scatter", mode: "lines", name: "prior (pool)", x: prior.x, y: prior.y, line: { color: c.muted, dash: "dot", width: 1.5 } },
            { type: "scatter", mode: "lines", name: "posterior", x: grid.x, y: grid.y, line: { color: c.accent, width: 2 }, fill: "tozeroy", fillcolor: c.accent + "22" },
            ...statesInSession.map((s) => {
              const v = cell >= 0 ? T.actions.reduce((acc, a) => acc + d.theta_true[s][cell][a], 0) : NaN;
              return { type: "scatter", mode: "lines", name: `truth if ${STATE_LABELS[s]}`, x: [v, v], y: [0, Math.max(...grid.y) * 1.05], line: { color: c.series[s], width: 2, dash: "dash" } };
            }),
          ]} layout={() => ({ xaxis: { range: [0, 1], title: { text: `P(${T.label.toLowerCase()})` } }, yaxis: { title: { text: "density" } },
            shapes: [{ type: "rect", x0: ci[0], x1: ci[1], y0: 0, y1: 1, yref: "paper", fillcolor: "rgba(127,127,127,0.10)", line: { width: 0 } }] })} />
          <Legend items={[["prior (pool)", "var(--muted)"], ["posterior", "var(--accent)"],
            ...statesInSession.map((s) => [`truth if ${STATE_LABELS[s]}`, `var(--s${s + 1})`] as [string, string])]} />
          <p className="note">90% credible interval {fmt(ci[0], 3)} – {fmt(ci[1], 3)}; dashed lines are the true values of the states this opponent visits (they differ by state, which is why a static average can miss).</p>
        </Panel>
      </div>

      <div className="grid g2" style={{ margin: "14px 0" }}>
        <Panel title="Aggression by street" sub="Share of bets and raises where one was allowed, with a 90% Beta(1,1) credible interval.">
          <Plot height={220} deps={[session]} data={(c) => [{
            type: "bar", x: aggr.map((r) => `${r.street} (n=${r.n})`), y: aggr.map((r) => r.mean), marker: { color: c.series[2] },
            error_y: { type: "data", symmetric: false, array: aggr.map((r) => r.hi - r.mean), arrayminus: aggr.map((r) => r.mean - r.lo), color: c.ink2, thickness: 1 },
            hovertemplate: "%{x}: %{y:.2f}<extra></extra>",
          }]} layout={() => ({ yaxis: { range: [0, 1], title: { text: "P(bet or raise)" } }, margin: { l: 48, r: 8, t: 6, b: 40 } })} />
        </Panel>
        <Panel title="Response to bet sizes" sub="Facing a postflop bet or raise, by the price of the call (small < 0.22 ≤ medium < 0.30 ≤ large < 0.36 ≤ over), 90% Dirichlet intervals.">
          <Plot height={220} deps={[session]} data={(c) => ["fold", "call", "raise"].map((a, j) => ({
            type: "bar", name: a, x: sizeRows.map((r) => `${r.size} (n=${r.n})`), y: sizeRows.map((r) => r.mean[j]), marker: { color: c.series[j] },
            error_y: { type: "data", symmetric: false, array: sizeRows.map((r) => r.hi[j] - r.mean[j]), arrayminus: sizeRows.map((r) => r.mean[j] - r.lo[j]), color: c.ink2, thickness: 1 },
            hovertemplate: `${a}: %{y:.2f}<extra>%{x}</extra>`,
          }))} layout={() => ({ barmode: "group", yaxis: { range: [0, 1] }, margin: { l: 36, r: 8, t: 6, b: 40 } })} />
          <Legend items={[["fold", "var(--s1)"], ["call", "var(--s2)"], ["raise", "var(--s3)"]]} />
        </Panel>
      </div>

      <Panel title="Action frequencies by decision family" sub="Observed shares in this session with 90% Dirichlet credible intervals (uniform prior over legal actions).">
        <div className="grid g3">
          {famRows.filter((r) => r.n > 0).map((r) => (
            <div key={r.name}>
              <div className="ps" style={{ fontFamily: "var(--mono)" }}>{r.name} · n = {r.n}</div>
              <Plot height={180} deps={[session]} data={(c) => [{
                type: "bar", x: r.acts, y: r.mean, marker: { color: c.series[0] },
                error_y: { type: "data", symmetric: false, array: r.hi.map((h, i) => h - r.mean[i]), arrayminus: r.mean.map((m, i) => m - r.lo[i]), color: c.ink2, thickness: 1 },
                hovertemplate: "%{x}: %{y:.2f}<extra></extra>",
              }]} layout={() => ({ yaxis: { range: [0, 1] }, margin: { l: 36, r: 6, t: 4, b: 30 }, showlegend: false })} />
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
