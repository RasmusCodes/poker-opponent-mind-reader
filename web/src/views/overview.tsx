import React from "react";
import { Experiment, Meta, fmt } from "../data";
import { KindBadge, Kpi, Panel, Verdict } from "../components/ui";

const QUESTIONS: { id: string; q: string; exps: string[]; tab: string }[] = [
  { id: "RQ1", q: "How many observations are needed to identify a tendency?", exps: ["RQ1-REAL", "RQ1-SYN"], tab: "real" },
  { id: "RQ2", q: "When does a hidden-Markov model beat static opponent statistics?", exps: ["RQ2-REAL", "RQ2-SYN", "EXP-HYBRID", "REP-HYBRID-50NL", "REP-DECOMP-50NL", "EXP-FIXED-SHARE", "REP-FIXED-200NL"], tab: "lab" },
  { id: "RQ3", q: "How quickly should an opponent model adapt?", exps: ["RQ3-REAL", "RQ3-SYN", "EXP-TILT"], tab: "lab" },
  { id: "RQ4", q: "How do we avoid over-fitting to small samples?", exps: ["RQ4-REAL", "RQ4-SYN", "PLU-SHOWDOWN"], tab: "real" },
  { id: "RQ5", q: "Can exploitative strategies earn more than a baseline against simulated opponents?", exps: ["RQ5-SYN"], tab: "strategy" },
];

export function Overview({ meta, go }: { meta: Meta; go: (t: string) => void }) {
  const byId = new Map<string, Experiment>(meta.experiments.map((e) => [e.experiment_id, e]));
  const hq = meta.provenance.handhq?.stats ?? {};
  const plu = meta.provenance.pluribus?.stats ?? {};
  return (
    <div>
      <h2>Reading an opponent from the actions they take</h2>
      <p className="lede">
        Every action is evidence about how an opponent plays, but only together with its situation: a raise first in from the
        button and a check-raise on the river say different things. This lab encodes each decision with its situation, keeps
        Bayesian estimates of what the opponent does in each one, lets hidden behavioural states switch over time
        (a hidden-Markov model), and asks when that machinery predicts real players better and what acting on it is worth.
      </p>
      <div className="grid g4" style={{ marginTop: 12 }}>
        <Kpi label="Real hands (HandHQ 25NL)" value={fmt(hq.hands_kept ?? null, 0)} note="6-max, 1-6 July 2009" />
        <Kpi label="Real decisions" value={fmt(hq.decisions ?? null, 0)} note="each with its full situation" />
        <Kpi label="Pluribus hands" value={fmt(plu.hands_kept ?? null, 0)} note="every hole card known" />
        <Kpi label="Experiments" value={meta.experiments.length} note="all results downloadable" />
      </div>
      <h2>Research questions and what the data said</h2>
      <div className="panel">
        {QUESTIONS.map((rq) => (
          <div className="rq" key={rq.id}>
            <div className="id">{rq.id}</div>
            <div>
              <div className="q">{rq.q}</div>
              {rq.exps.map((id) => {
                const e = byId.get(id);
                if (!e) return null;
                return (
                  <div key={id} style={{ marginTop: 6 }}>
                    <div className="a">{e.headline}</div>
                    <div className="tags"><span className="badge">{id}</span><KindBadge kind={e.data_kind} /><Verdict v={e.verdict} /></div>
                  </div>
                );
              })}
              <div style={{ marginTop: 6 }}><a href={`#${rq.tab}`} onClick={(ev) => { ev.preventDefault(); go(rq.tab); }}>Explore →</a></div>
            </div>
          </div>
        ))}
      </div>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title="How to read the labels">
          <p className="note" style={{ fontSize: 13, color: "var(--ink-2)" }}>
            <b>Synthetic</b>: simulated opponents whose hidden states and true action probabilities are known.{" "}
            <b>Historical · out of sample</b>: real HandHQ hands, parameters fitted on 1-3 July, choices made on 4 July, scored once on
            5-6 July as fixed in the pre-registration. <b>Historical</b>: descriptive analysis of real hands.
            Verdicts refer to the pre-registered hypotheses; anything marked exploratory was added after the results were known.
          </p>
        </Panel>
        <Panel title="What this is not">
          <p className="note" style={{ fontSize: 13, color: "var(--ink-2)" }}>
            Not a solver (the sibling project poker-ecosystem computes equilibria) and not an investment signal. The strategy results
            are a simulation with a simplified bet menu against synthetic opponents: they show what an opponent model can be worth
            under these assumptions, not a win rate at a real table.
          </p>
        </Panel>
      </div>
    </div>
  );
}
