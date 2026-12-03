import React from "react";
import { Row, fmt, load, pct } from "../data";
import { Legend, Loading, Panel, Plot, Slider, Table, TableView, Verdict, useData } from "../components/ui";
import { betaInterval, betaPdfGrid } from "../engine/beta";
import { bayesCall, evpi, mdf, price, regretCurve } from "../engine/river";

interface StratData { bb100: Row[]; paired: Row[]; hmm_states: Row[]; record: Row | null }
const HEROES = ["baseline", "exploit_population", "exploit_static", "exploit_hmm", "exploit_oracle"];
const HERO_LABEL: Record<string, string> = { baseline: "Baseline (no model)", exploit_population: "Exploit: pool only", exploit_static: "Exploit: static model",
  exploit_hmm: "Exploit: HMM", exploit_oracle: "Exploit: oracle (true state)" };

export function Strategy() {
  const { data, error } = useData<StratData>(() => load<StratData>("strategy.json"));
  return (
    <div>
      <h2>Strategy: what is exploiting the model worth?</h2>
      <p className="lede">Five heroes play heads-up against simulated opponents with the same decks (common random numbers). They share one
        decision skeleton and differ only in where their beliefs come from: none, the pool, a per-opponent static model, the HMM, or the
        true hidden state. 8 seeds × 3,000 hands per opponent profile. A simulation with a simplified bet menu, not a real-table win rate.</p>
      {data ? <Results d={data} /> : <Loading error={error} />}
      <RiverGame />
    </div>
  );
}

function Results({ d }: { d: StratData }) {
  const profiles = Array.from(new Set(d.bb100.map((r) => r.profile as string)));
  const pooled = d.paired.filter((r) => String(r.profile).startsWith("ALL"));
  return (
    <>
      <div className="panel" style={{ marginTop: 10 }}>
        <div className="ph"><span className="pt">Win rate by opponent profile (bb/100, 95% interval over seeds)</span><Verdict v={d.record?.verdict} /></div>
        <div className="ps">{d.record?.headline}</div>
        <Plot height={560} deps={[d]} data={(c) => HEROES.map((h, i) => {
          const rows = profiles.map((p) => d.bb100.find((r) => r.profile === p && r.hero === h) as Row);
          return {
            type: "scatter", mode: "markers", name: HERO_LABEL[h], y: profiles.map((_, k) => k + (i - 2) * 0.16), x: rows.map((r) => r.bb100),
            error_x: { type: "data", symmetric: false, array: rows.map((r) => r.ci_hi - r.bb100), arrayminus: rows.map((r) => r.bb100 - r.ci_lo), color: c.series[i], thickness: 1.2, width: 0 },
            marker: { color: c.series[i], size: 8 }, text: profiles.map((p) => p.replace(/_/g, " ")),
            hovertemplate: `${HERO_LABEL[h]}: %{x:.1f} bb/100<extra>%{text}</extra>`,
          };
        })} layout={() => ({ xaxis: { title: { text: "hero win rate (bb/100)" } }, margin: { l: 150, r: 14, t: 6, b: 40 },
          yaxis: { tickvals: profiles.map((_, k) => k), ticktext: profiles.map((p) => p.replace(/_/g, " ")), range: [-0.6, profiles.length - 0.4], zeroline: false } })} />
        <Legend items={HEROES.map((h, i) => [HERO_LABEL[h], `var(--s${i + 1})`] as [string, string])} />
        <TableView rows={d.bb100} cols={[{ key: "profile", label: "opponent" }, { key: "hero", label: "hero", render: (r) => HERO_LABEL[r.hero] ?? r.hero },
          { key: "bb100", label: "bb/100", num: true, digits: 1 }, { key: "ci_lo", label: "95% lo", num: true, digits: 1 }, { key: "ci_hi", label: "95% hi", num: true, digits: 1 }]} />
      </div>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title="Paired differences vs the baseline" sub="Same decks, same opponent seed: the difference removes most card luck. Intervals over 8 seeds.">
          <Table rows={d.paired.filter((r) => !String(r.profile).startsWith("ALL"))} max={60} cols={[{ key: "profile", label: "opponent" }, { key: "comparison", label: "comparison" },
            { key: "mean", label: "Δ bb/100", num: true, digits: 1 }, { key: "ci", label: "95% CI", num: true, render: (r) => `${fmt(r.ci_lo, 1)} … ${fmt(r.ci_hi, 1)}` }]} />
        </Panel>
        <Panel title="Pooled over all profiles (supplementary)" sub="Not a pre-registered test: every (profile, seed) match counts once.">
          <Table rows={pooled} cols={[{ key: "comparison", label: "comparison" }, { key: "mean", label: "Δ bb/100", num: true, digits: 1 },
            { key: "ci", label: "95% CI", num: true, render: (r) => `${fmt(r.ci_lo, 1)} … ${fmt(r.ci_hi, 1)}` }]} />
          <h3>States the exploiters learned from the training pool</h3>
          <Table rows={d.hmm_states} cols={[{ key: "label", label: "state" }, { key: "open_or_limp", label: "plays first in", num: true, render: (r) => pct(r.open_or_limp) },
            { key: "bet_when_checked_to", label: "bets when checked to", num: true, render: (r) => pct(r.bet_when_checked_to) },
            { key: "fold_vs_bet", label: "folds to bet", num: true, render: (r) => pct(r.fold_vs_bet) }, { key: "bluff_share", label: "weak share of bets", num: true, render: (r) => pct(r.bluff_share) }]} />
        </Panel>
      </div>
    </>
  );
}

function RiverGame() {
  const [pot, setPot] = React.useState(10);
  const [bet, setBet] = React.useState(7.5);
  const [k, setK] = React.useState(3);
  const [n, setN] = React.useState(10);
  const [a, setA] = React.useState(2);
  const [b, setB] = React.useState(5);
  const [trueBeta, setTrueBeta] = React.useState(0.35);
  const kk = Math.min(k, n);
  const post = { a: a + kk, b: b + n - kk };
  const r = bayesCall(post, pot, bet);
  const ci = betaInterval(post, 0.9);
  const g = betaPdfGrid(post, 301);
  const info = evpi(post, pot, bet);
  const regret = React.useMemo(() => regretCurve(trueBeta, pot, bet, [0, 2, 5, 10, 20, 40, 80, 160], { a, b }, 2500, 3), [trueBeta, pot, bet, a, b]);
  return (
    <>
      <h2>The river bluff-catcher, exactly</h2>
      <div className="grid g2">
        <Panel title="Call or fold against a polarised bet?" sub="The opponent bets with value hands (we lose) or bluffs (we win). β = bluff share of their betting range.">
          <div className="eq">{`EV(call) = β·(P + B) − (1 − β)·B = β·(P + 2B) − B
call  ⇔  β > α = B / (P + 2B) = ${fmt(price(pot, bet), 3)}      (equilibrium bluff share; MDF = P/(P+B) = ${fmt(mdf(pot, bet), 3)})
posterior β | ${kk} bluffs in ${n} shown bets ~ Beta(${fmt(post.a, 1)}, ${fmt(post.b, 1)})`}</div>
          <div className="controls">
            <Slider label="Pot P (bb)" min={2} max={40} step={0.5} value={pot} onChange={setPot} />
            <Slider label="Bet B (bb)" min={1} max={40} step={0.5} value={bet} onChange={setBet} />
            <Slider label="Bluffs seen k" min={0} max={n} step={1} value={kk} onChange={setK} />
            <Slider label="Shown bets n" min={0} max={60} step={1} value={n} onChange={setN} />
            <Slider label="Prior a (bluffs)" min={0.5} max={20} step={0.5} value={a} onChange={setA} />
            <Slider label="Prior b (value)" min={0.5} max={20} step={0.5} value={b} onChange={setB} />
          </div>
          <Plot height={230} deps={[pot, bet, kk, n, a, b]} data={(c) => [
            { type: "scatter", mode: "lines", name: "posterior of β", x: g.x, y: g.y, line: { color: c.accent, width: 2 }, fill: "tozeroy", fillcolor: c.accent + "22" },
            { type: "scatter", mode: "lines", name: "break-even α", x: [r.threshold, r.threshold], y: [0, Math.max(...g.y) * 1.05], line: { color: c.bad, dash: "dash", width: 2 } },
          ]} layout={() => ({ xaxis: { range: [0, 1], title: { text: "β (bluff share)" } }, yaxis: { title: { text: "density" } },
            shapes: [{ type: "rect", x0: ci[0], x1: ci[1], y0: 0, y1: 1, yref: "paper", fillcolor: "rgba(127,127,127,0.10)", line: { width: 0 } }] })} />
          <Legend items={[["posterior of β (shaded: 90% interval)", "var(--accent)"], ["break-even α", "var(--bad)"]]} />
          <p><b>{r.call ? "Call" : "Fold"}</b>: posterior mean β = {fmt(r.mean, 3)} vs α = {fmt(r.threshold, 3)}; EV(call) at the mean = {fmt(r.ev, 2)} bb;
            P(β &gt; α) = {pct(r.pAbove)}. Value of knowing β exactly (EVPI) = {fmt(info, 3)} bb.</p>
          <p className="note">EV is linear in β, so the Bayes decision needs only the posterior mean; the uncertainty prices the value of more information.</p>
        </Panel>
        <Panel title="Bayes rule vs raw frequency: expected loss after n showdowns" sub="Loss relative to knowing β, averaged over 2,500 simulated samples (seeded).">
          <Slider label="True bluff share β" min={0.05} max={0.8} step={0.01} value={trueBeta} onChange={setTrueBeta} />
          <Plot height={260} deps={[regret]} data={(c) => [
            { type: "scatter", mode: "lines+markers", name: "Bayes (posterior mean)", x: regret.map((x) => x.n), y: regret.map((x) => x.bayes), line: { color: c.series[0], width: 2 }, marker: { size: 8 } },
            { type: "scatter", mode: "lines+markers", name: "raw frequency (MLE)", x: regret.map((x) => x.n), y: regret.map((x) => x.mle), line: { color: c.series[1], width: 2 }, marker: { size: 8 } },
          ]} layout={() => ({ xaxis: { title: { text: "shown bets observed (n)" } }, yaxis: { title: { text: "expected loss (bb per decision)" } } })} />
          <Legend items={[["Bayes (posterior mean)", "var(--s1)"], ["raw frequency (MLE)", "var(--s2)"]]} />
        </Panel>
      </div>
    </>
  );
}
