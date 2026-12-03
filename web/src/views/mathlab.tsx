import React from "react";
import { fmt } from "../data";
import { Legend, Panel, Plot, Slider } from "../components/ui";
import { betaInterval, betaPdfGrid } from "../engine/beta";
import { Mat, baumWelchStep, posteriors, viterbi } from "../engine/hmm";
import { rng } from "../engine/sampler";

const SYM = ["fold", "call", "raise"];
const REPO = "https://github.com/RasmusCodes/poker-opponent-mind-reader/blob/main/tutorials/";

export function MathLab() {
  return (
    <div>
      <h2>Mathematics, interactively</h2>
      <p className="lede">Each widget runs the same algorithm as the Python package (the TypeScript port is checked against Python's numbers
        in the test suite). Derivations step by step are in the <a href={REPO} target="_blank" rel="noreferrer">tutorials</a>.</p>
      <BetaUpdater />
      <Trellis />
      <BaumWelch />
      <div className="grid g2" style={{ marginTop: 14 }}><Forgetting /><Simplex /></div>
    </div>
  );
}

function BetaUpdater() {
  const [a, setA] = React.useState(2);
  const [b, setB] = React.useState(6);
  const [obs, setObs] = React.useState<number[]>([1, 0, 0, 1, 0]);
  const k = obs.reduce((s, x) => s + x, 0), n = obs.length;
  const post = { a: a + k, b: b + n - k };
  const g = betaPdfGrid(post, 301), pr = betaPdfGrid({ a, b }, 301);
  const lik = pr.x.map((x) => Math.pow(x, k) * Math.pow(1 - x, n - k));
  const lmax = Math.max(...lik) || 1, gmax = Math.max(...g.y);
  const hist = obs.map((_, i) => {
    const kk = obs.slice(0, i + 1).reduce((s, x) => s + x, 0);
    const p = { a: a + kk, b: b + i + 1 - kk };
    const ci = betaInterval(p, 0.9);
    return { m: p.a / (p.a + p.b), lo: ci[0], hi: ci[1] };
  });
  const w = n / (a + b + n);
  return (
    <Panel title="1 · Bayes' rule for one tendency (Beta-Binomial)" sub="Each observation: did the opponent bluff when they bet into you (shown at showdown)? Click to add evidence.">
      <div className="controls">
        <Slider label="Prior a (pseudo-bluffs)" min={0.5} max={20} step={0.5} value={a} onChange={setA} />
        <Slider label="Prior b (pseudo-value bets)" min={0.5} max={20} step={0.5} value={b} onChange={setB} />
        <button className="btn" onClick={() => setObs([...obs, 1])}>+ bluff</button>
        <button className="btn ghost" onClick={() => setObs([...obs, 0])}>+ value</button>
        <button className="btn ghost" onClick={() => setObs([])}>reset</button>
      </div>
      <div className="eq">{`prior Beta(${a}, ${b})  ×  likelihood p^${k}(1−p)^${n - k}  ∝  posterior Beta(${fmt(post.a, 1)}, ${fmt(post.b, 1)})
posterior mean = (a + k)/(a + b + n) = ${fmt(post.a / (post.a + post.b), 3)} = w·(k/n) + (1 − w)·a/(a + b),  w = n/(a + b + n) = ${fmt(w, 3)}`}</div>
      <div className="grid g2">
        <Plot height={240} deps={[a, b, obs.length, k]} data={(c) => [
          { type: "scatter", mode: "lines", name: "prior", x: pr.x, y: pr.y, line: { color: c.muted, dash: "dot", width: 1.5 } },
          { type: "scatter", mode: "lines", name: "likelihood (scaled)", x: pr.x, y: lik.map((v) => (v / lmax) * gmax), line: { color: c.series[1], dash: "dash", width: 1.5 } },
          { type: "scatter", mode: "lines", name: "posterior", x: g.x, y: g.y, line: { color: c.accent, width: 2 }, fill: "tozeroy", fillcolor: c.accent + "22" },
        ]} layout={() => ({ xaxis: { range: [0, 1], title: { text: "bluff share p" } }, yaxis: { title: { text: "density" } } })} />
        <Plot height={240} deps={[a, b, obs.length, k]} data={(c) => [
          { type: "scatter", mode: "lines", name: "90% interval", x: [...hist.map((_, i) => i + 1), ...hist.map((_, i) => i + 1).reverse()], y: [...hist.map((h) => h.hi), ...hist.map((h) => h.lo).reverse()], fill: "toself", fillcolor: c.series[0] + "22", line: { width: 0 }, hoverinfo: "skip" },
          { type: "scatter", mode: "lines+markers", name: "posterior mean", x: hist.map((_, i) => i + 1), y: hist.map((h) => h.m), line: { color: c.series[0], width: 2 }, marker: { size: 8 } },
        ]} layout={() => ({ xaxis: { title: { text: "observations" } }, yaxis: { range: [0, 1], title: { text: "estimate" } } })} />
      </div>
      <Legend items={[["prior", "var(--muted)"], ["likelihood", "var(--s2)"], ["posterior", "var(--accent)"], ["posterior mean ± 90%", "var(--s1)"]]} />
    </Panel>
  );
}

function hmmParams(stay: number, eT: number[], eL: number[]) {
  const pi = [0.5, 0.5];
  const A: Mat = [[stay, 1 - stay], [1 - stay, stay]];
  return { pi, A, E: [eT, eL] };
}

function Trellis() {
  const [stay, setStay] = React.useState(0.9);
  const [tightFold, setTightFold] = React.useState(0.7);
  const [looseFold, setLooseFold] = React.useState(0.25);
  const [obs, setObs] = React.useState<number[]>([0, 0, 1, 0, 2, 1, 1, 2, 1, 0]);
  const eT = [tightFold, (1 - tightFold) * 0.65, (1 - tightFold) * 0.35];
  const eL = [looseFold, (1 - looseFold) * 0.6, (1 - looseFold) * 0.4];
  const { pi, A, E } = hmmParams(stay, eT, eL);
  const B = obs.map((o) => [E[0][o], E[1][o]]);
  const P = posteriors(pi, A, B);
  const V = viterbi(pi, A, B);
  const T = obs.length;
  const ts = obs.map((_, t) => t + 1);
  const heat = (z: number[][], title: string) => (
    <Plot height={130} deps={[stay, tightFold, looseFold, obs.join("")]} data={(c) => [{
      type: "heatmap", z: [z.map((r) => r[0]), z.map((r) => r[1])], x: ts, y: ["Tight", "Loose"], zmin: 0, zmax: 1,
      colorscale: [[0, c.surface2], [1, c.series[0]]], showscale: false, texttemplate: "%{z:.2f}", textfont: { size: 10, color: c.ink },
      hovertemplate: `${title} t=%{x} %{y}: %{z:.3f}<extra></extra>`,
    }]} layout={() => ({ margin: { l: 52, r: 8, t: 18, b: 22 }, title: { text: title, font: { size: 11 }, x: 0.01, y: 0.98 } })} />
  );
  return (
    <Panel title="2 · Forward-backward and Viterbi on a two-state opponent" sub="Click an action to cycle it (fold → call → raise). Tight folds more; the opponent switches state with probability 1 − stay per hand.">
      <div className="controls">
        <Slider label="Stay probability" min={0.5} max={0.99} step={0.01} value={stay} onChange={setStay} />
        <Slider label="P(fold | tight)" min={0.05} max={0.95} step={0.01} value={tightFold} onChange={setTightFold} />
        <Slider label="P(fold | loose)" min={0.05} max={0.95} step={0.01} value={looseFold} onChange={setLooseFold} />
        <button className="btn ghost" onClick={() => setObs([...obs, 1].slice(0, 24))}>+ hand</button>
        <button className="btn ghost" onClick={() => setObs(obs.slice(0, Math.max(2, obs.length - 1)))}>− hand</button>
      </div>
      <div className="chips" style={{ margin: "4px 0 8px" }}>
        {obs.map((o, t) => <span key={t} className="chip" onClick={() => setObs(obs.map((x, i) => (i === t ? (x + 1) % 3 : x)))}>{t + 1}: {SYM[o]}</span>)}
      </div>
      <div className="eq">{`α̂_t = (α̂_{t−1} A) ⊙ b_t / c_t     β̂_t = A (b_{t+1} ⊙ β̂_{t+1}) / c_{t+1}     γ_t = α̂_t ⊙ β̂_t     log P(o) = Σ log c_t = ${fmt(P.loglik, 4)}
δ_t(j) = max_i [δ_{t−1}(i) + log A_ij] + log b_t(j)     best path: ${V.path.map((s) => (s === 0 ? "T" : "L")).join(" ")}  (log joint ${fmt(V.logprob, 3)})`}</div>
      <div className="grid g3">
        {heat(P.alpha, "α̂ forward: P(state | o_1..o_t)")}
        {heat(P.beta.map((r) => { const m = Math.max(...r); return r.map((v) => v / m); }), "β̂ backward (scaled per t)")}
        {heat(P.gamma, "γ smoothed: P(state | all o)")}
      </div>
      <Plot height={190} deps={[stay, tightFold, looseFold, obs.join("")]} data={(c) => {
        const edges: object[] = [];
        for (let t = 1; t < T; t++) for (let j = 0; j < 2; j++) {
          const i = V.psi[t][j];
          const onPath = V.path[t] === j && V.path[t - 1] === i;
          edges.push({ type: "scatter", mode: "lines", x: [t, t + 1], y: [i, j], line: { color: onPath ? c.accent : c.rule, width: onPath ? 3 : 1 }, hoverinfo: "skip", showlegend: false });
        }
        const nodes = { type: "scatter", mode: "markers+text", x: ts.flatMap((t) => [t, t]), y: ts.flatMap(() => [0, 1]),
          text: V.delta.flatMap((r) => r.map((v) => v.toFixed(1))), textposition: "top center", textfont: { size: 9, color: c.muted },
          marker: { size: 12, color: ts.flatMap((_, t) => [V.path[t] === 0 ? c.accent : c.surface2, V.path[t] === 1 ? c.accent : c.surface2]), line: { color: c.ink2, width: 1 } },
          hovertemplate: "t=%{x} δ=%{text}<extra></extra>", showlegend: false };
        return [...edges, nodes];
      }} layout={() => ({ yaxis: { tickvals: [0, 1], ticktext: ["Tight", "Loose"], range: [-0.5, 1.6] }, xaxis: { title: { text: "Viterbi trellis: back-pointers ψ (lines), log δ (labels), best path highlighted" } }, margin: { l: 52, r: 8, t: 6, b: 40 } })} />
    </Panel>
  );
}

function BaumWelch() {
  const truth = { pi: [0.5, 0.5], A: [[0.95, 0.05], [0.08, 0.92]], E: [[0.7, 0.2, 0.1], [0.2, 0.4, 0.4]] };
  const data = React.useMemo(() => {
    const r = rng(11);
    let s = 0;
    const o: number[] = [];
    for (let t = 0; t < 300; t++) {
      if (t > 0 && r() > truth.A[s][s]) s = 1 - s;
      const u = r();
      o.push(u < truth.E[s][0] ? 0 : u < truth.E[s][0] + truth.E[s][1] ? 1 : 2);
    }
    return o;
  }, []);
  const init = { pi: [0.5, 0.5], A: [[0.7, 0.3], [0.3, 0.7]], E: [[0.4, 0.35, 0.25], [0.3, 0.33, 0.37]] };
  const [par, setPar] = React.useState(init);
  const [hist, setHist] = React.useState<number[]>([]);
  const step = (times: number) => {
    let p = par;
    const h = hist.slice();
    for (let i = 0; i < times; i++) {
      const r = baumWelchStep(p.pi, p.A, p.E, data);
      h.push(r.loglik);
      p = { pi: r.pi, A: r.A, E: r.E };
    }
    setPar(p);
    setHist(h);
  };
  const rows = [0, 1].map((k) => ({ state: k, fold: par.E[k][0], call: par.E[k][1], raise: par.E[k][2], stay: par.A[k][k] }));
  return (
    <Panel title="3 · Learning the parameters: Baum-Welch (EM)" sub="300 simulated hands from a known 2-state model. Each EM step can only increase the likelihood.">
      <div className="controls">
        <button className="btn" onClick={() => step(1)}>EM step</button>
        <button className="btn ghost" onClick={() => step(20)}>20 steps</button>
        <button className="btn ghost" onClick={() => { setPar(init); setHist([]); }}>reset</button>
      </div>
      <div className="grid g2">
        <Plot height={220} deps={[hist.length]} data={(c) => [{ type: "scatter", mode: "lines+markers", x: hist.map((_, i) => i + 1), y: hist, line: { color: c.series[0], width: 2 }, marker: { size: 6 }, hovertemplate: "iteration %{x}: %{y:.3f}<extra></extra>" }]}
          layout={() => ({ xaxis: { title: { text: "EM iteration" } }, yaxis: { title: { text: "log-likelihood (before the update)" } }, showlegend: false,
            annotations: hist.length ? [] : [{ text: "Press “EM step” to start from a deliberately poor guess", showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }] })} />
        <div className="scroll">
          <table className="t"><thead><tr><th>state</th><th className="n">P(fold)</th><th className="n">P(call)</th><th className="n">P(raise)</th><th className="n">stay</th></tr></thead>
            <tbody>{rows.map((r) => <tr key={r.state}><td>{r.state}</td><td className="n">{fmt(r.fold)}</td><td className="n">{fmt(r.call)}</td><td className="n">{fmt(r.raise)}</td><td className="n">{fmt(r.stay)}</td></tr>)}
              <tr><td className="ps">truth A</td><td className="n">0.700</td><td className="n">0.200</td><td className="n">0.100</td><td className="n">0.950</td></tr>
              <tr><td className="ps">truth B</td><td className="n">0.200</td><td className="n">0.400</td><td className="n">0.400</td><td className="n">0.920</td></tr></tbody></table>
          <p className="note">Labels can come out swapped (state 0 ↔ 1): the likelihood does not care which state is called which.</p>
        </div>
      </div>
    </Panel>
  );
}

function Forgetting() {
  const [D, setD] = React.useState(100);
  const [delta, setDelta] = React.useState(0.25);
  const [sigma2, setSigma2] = React.useState(0.2);
  const lams: number[] = [];
  for (let l = 0.5; l < 0.9995; l += 0.0025) lams.push(l);
  const h = 1 / D;
  const vari = lams.map((l) => sigma2 * (1 - l) / (1 + l));
  const bias = lams.map((l) => delta * delta * h / (1 - (1 - h) * l * l));
  const tot = vari.map((v, i) => v + bias[i]);
  const best = tot.indexOf(Math.min(...tot));
  return (
    <Panel title="4 · How fast to forget: bias against variance" sub="Exponential forgetting with weight λ per hand: noise shrinks with memory, staleness grows with it.">
      <div className="controls">
        <Slider label="Regime length D" min={10} max={1000} step={10} value={D} onChange={setD} show={(v) => `${v} hands`} />
        <Slider label="Jump Δ" min={0.02} max={0.5} step={0.01} value={delta} onChange={setDelta} />
        <Slider label="Noise σ²" min={0.02} max={0.25} step={0.01} value={sigma2} onChange={setSigma2} />
      </div>
      <div className="eq">{`MSE(λ) ≈ σ²(1 − λ)/(1 + λ)  +  Δ²·h/(1 − (1 − h)λ²),   h = 1/D
best λ ≈ ${fmt(lams[best], 3)}  (memory ≈ ${Math.round(1 / (1 - lams[best]))} hands)`}</div>
      <Plot height={220} deps={[D, delta, sigma2]} data={(c) => [
        { type: "scatter", mode: "lines", name: "variance", x: lams, y: vari, line: { color: c.series[0], width: 2 } },
        { type: "scatter", mode: "lines", name: "bias²", x: lams, y: bias, line: { color: c.series[1], width: 2 } },
        { type: "scatter", mode: "lines", name: "total", x: lams, y: tot, line: { color: c.ink, width: 2 } },
        { type: "scatter", mode: "markers", name: "best λ", x: [lams[best]], y: [tot[best]], marker: { color: c.accent, size: 10 } },
      ]} layout={() => ({ xaxis: { title: { text: "λ" } }, yaxis: { title: { text: "mean squared error" }, type: "log" } })} />
      <Legend items={[["variance", "var(--s1)"], ["bias²", "var(--s2)"], ["total", "var(--ink)"]]} />
    </Panel>
  );
}

function gammaSample(r: () => number, shape: number): number {
  // Marsaglia-Tsang; boost shapes below 1
  if (shape < 1) return gammaSample(r, shape + 1) * Math.pow(r(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x = 0, v = 0;
    do {
      const u1 = r(), u2 = r();
      x = Math.sqrt(-2 * Math.log(u1 || 1e-12)) * Math.cos(2 * Math.PI * u2);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = r();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function Simplex() {
  const [cf, setCf] = React.useState(6);
  const [cc, setCc] = React.useState(3);
  const [cr, setCr] = React.useState(1);
  const [alpha0, setAlpha0] = React.useState(1);
  const alpha = [cf + alpha0, cc + alpha0, cr + alpha0];
  const pts = React.useMemo(() => {
    const r = rng(5);
    const out: number[][] = [];
    for (let i = 0; i < 1200; i++) {
      const g = alpha.map((a) => gammaSample(r, a));
      const s = g[0] + g[1] + g[2];
      out.push(g.map((v) => v / s));
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cf, cc, cr, alpha0]);
  const xy = (p: number[]) => [p[1] + p[2] / 2, (p[2] * Math.sqrt(3)) / 2];
  const a0 = alpha[0] + alpha[1] + alpha[2];
  const mean = alpha.map((a) => a / a0);
  return (
    <Panel title="5 · Three actions at once: the Dirichlet posterior" sub="Each point is one plausible (fold, call, raise) distribution given the counts. Corners: always fold / call / raise.">
      <div className="controls">
        <Slider label="Folds seen" min={0} max={60} step={1} value={cf} onChange={setCf} />
        <Slider label="Calls seen" min={0} max={60} step={1} value={cc} onChange={setCc} />
        <Slider label="Raises seen" min={0} max={60} step={1} value={cr} onChange={setCr} />
        <Slider label="Prior α each" min={0.2} max={10} step={0.1} value={alpha0} onChange={setAlpha0} />
      </div>
      <div className="eq">{`posterior Dirichlet(${alpha.map((a) => fmt(a, 1)).join(", ")}),  mean = (${mean.map((m) => fmt(m, 2)).join(", ")})`}</div>
      <Plot height={260} deps={[cf, cc, cr, alpha0]} data={(c) => [
        { type: "scatter", mode: "lines", x: [0, 1, 0.5, 0], y: [0, 0, Math.sqrt(3) / 2, 0], line: { color: c.axis, width: 1 }, hoverinfo: "skip", showlegend: false },
        { type: "scatter", mode: "markers", x: pts.map((p) => xy(p)[0]), y: pts.map((p) => xy(p)[1]), marker: { color: c.series[0], size: 3, opacity: 0.35 }, hoverinfo: "skip", showlegend: false },
        { type: "scatter", mode: "markers", x: [xy(mean)[0]], y: [xy(mean)[1]], marker: { color: c.series[1], size: 11, line: { color: c.surface, width: 2 } }, name: "posterior mean", hovertemplate: "mean<extra></extra>" },
        { type: "scatter", mode: "text", x: [-0.02, 1.02, 0.5], y: [-0.05, -0.05, Math.sqrt(3) / 2 + 0.05], text: ["fold", "call", "raise"], textfont: { color: c.ink2 }, hoverinfo: "skip", showlegend: false },
      ]} layout={() => ({ xaxis: { visible: false, range: [-0.1, 1.1] }, yaxis: { visible: false, range: [-0.1, 0.95], scaleanchor: "x" }, margin: { l: 8, r: 8, t: 8, b: 8 } })} />
    </Panel>
  );
}
