import React from "react";
import { Experiment, Meta, Row, fmt, load } from "../data";
import { KindBadge, Legend, Panel, Plot, Table, Verdict, download, useData } from "../components/ui";

interface SynData { rq1: { identification: Row[]; kl_rates: Row[]; beta_concentration: Row[] }; rq2: Row[]; rq3: { best_lambda: Row[]; curves: Row[] }; rq4: { learning_curves: Row[]; model_size: Row[] } }

export function Experiments({ meta }: { meta: Meta }) {
  const [sel, setSel] = React.useState(0);
  const syn = useData<SynData>(() => load<SynData>("synthetic.json"));
  const exps = meta.experiments;
  const e: Experiment | undefined = exps[sel];
  return (
    <div>
      <h2>Experiments</h2>
      <p className="lede">Every study writes the same record: id, research question, data kind, timestamps, package and model version, git
        commit, seeds, configuration, data provenance, metrics and tables. Click a row for details and downloads.</p>
      <div className="controls" style={{ paddingTop: 0 }}>
        <button className="btn ghost" onClick={() => download("mindreader-experiments.json", JSON.stringify(meta, null, 1))}>Download all records (JSON)</button>
      </div>
      <Table rows={exps as unknown as Row[]} selected={sel} onRow={(_, i) => setSel(i)} cols={[
        { key: "experiment_id", label: "id" }, { key: "research_question", label: "RQ" },
        { key: "data_kind", label: "data", render: (r) => <KindBadge kind={r.data_kind} /> },
        { key: "headline", label: "headline", render: (r) => <span style={{ fontSize: 12 }}>{r.headline}</span> },
        { key: "verdict", label: "verdict", render: (r) => <Verdict v={r.verdict} /> },
      ]} />
      {e && (
        <div className="grid g2" style={{ marginTop: 14 }}>
          <Panel title={`${e.experiment_id} · ${e.title}`} sub={`created ${e.created} · commit ${e.git_commit ?? "–"}`}>
            <Table rows={Object.entries(e.metrics).map(([k, v]) => ({ metric: k, value: v }))} cols={[{ key: "metric", label: "metric" }, { key: "value", label: "value", num: true, digits: 4 }]} />
            <h3>Downloads</h3>
            <div className="chips">
              <a className="chip" href={`data/results/${e.experiment_id}/result.json`} download>result.json</a>
              {Object.entries(e.tables ?? {}).map(([name, file]) => <a key={name} className="chip" href={`data/results/${e.experiment_id}/${file}`} download>{file}</a>)}
            </div>
          </Panel>
          <Panel title="Configuration and provenance">
            <pre className="eq" style={{ whiteSpace: "pre-wrap", maxHeight: 360, overflow: "auto" }}>{JSON.stringify({ config: (e as any).config, seeds: (e as any).seeds, data_provenance: (e as any).data_provenance }, null, 1)}</pre>
          </Panel>
        </div>
      )}
      {syn.data && e && <Figures id={e.experiment_id} s={syn.data} />}
    </div>
  );
}

function Figures({ id, s }: { id: string; s: SynData }) {
  if (id === "RQ2-SYN") {
    const seps = ["close", "medium", "far"];
    const durs = Array.from(new Set(s.rq2.map((r) => (r.duration === null ? "∞" : String(r.duration)))));
    const z = seps.map((sp) => durs.map((d) => s.rq2.find((r) => r.separation === sp && (r.duration === null ? "∞" : String(r.duration)) === d)?.hmm_minus_static ?? null));
    return (
      <Panel title="Phase diagram: HMM minus static log-loss (negative = HMM better)" sub="Rows: how different the two states are; columns: mean regime length in hands.">
        <Plot height={260} deps={[id]} data={(c) => [{ type: "heatmap", z, x: durs, y: seps, colorscale: [[0, c.series[0]], [1, c.surface2]], zmax: 0,
          texttemplate: "%{z:.3f}", textfont: { color: c.ink, size: 11 }, hovertemplate: "regimes %{x}, %{y}: %{z:.4f}<extra></extra>", colorbar: { title: { text: "Δ" } } }]}
          layout={() => ({ xaxis: { title: { text: "regime length (hands)" }, type: "category" }, yaxis: { title: { text: "state separation" } } })} />
      </Panel>
    );
  }
  if (id === "RQ3-SYN") {
    const durs = Array.from(new Set(s.rq3.curves.map((r) => (r.duration === null ? "∞" : String(r.duration)))));
    return (
      <Panel title="Log-loss against the forgetting factor, by regime length" sub="Each line is one regime length; the minimum moves right (longer memory) as regimes get longer.">
        <Plot height={300} deps={[id]} data={(c) => durs.map((d, i) => {
          const rows = s.rq3.curves.filter((r) => (r.duration === null ? "∞" : String(r.duration)) === d);
          return { type: "scatter", mode: "lines+markers", name: `regimes ${d}`, x: rows.map((r) => r.lambda), y: rows.map((r) => r.test_log_loss), line: { color: c.series[i % 8], width: 2 }, marker: { size: 6 } };
        })} layout={() => ({ xaxis: { title: { text: "λ" } }, yaxis: { title: { text: "test log-loss" } } })} />
        <Legend items={durs.map((d, i) => [`regimes ${d}`, `var(--s${(i % 8) + 1})`] as [string, string])} />
      </Panel>
    );
  }
  if (id === "RQ4-SYN") {
    const models = Array.from(new Set(s.rq4.learning_curves.map((r) => r.model as string)));
    return (
      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title="Learning curves: log-loss by hands already seen" sub="Stationary opponents of random styles; held-out players.">
          <Plot height={300} deps={[id]} data={(c) => models.slice(0, 8).map((m, i) => {
            const rows = s.rq4.learning_curves.filter((r) => r.model === m);
            return { type: "scatter", mode: "lines+markers", name: m, x: rows.map((r) => (r.hands_seen_from + r.hands_seen_to) / 2 + 1), y: rows.map((r) => r.log_loss), line: { color: c.series[i], width: 2 }, marker: { size: 6 } };
          })} layout={() => ({ xaxis: { type: "log", title: { text: "hands seen" } }, yaxis: { title: { text: "log-loss" } } })} />
          <Legend items={models.slice(0, 8).map((m, i) => [m, `var(--s${i + 1})`] as [string, string])} />
        </Panel>
        <Panel title="Model size: train vs held-out likelihood" sub="3-state truth; the held-out curve, not the training curve, decides.">
          <Plot height={300} deps={[id]} data={(c) => [
            { type: "scatter", mode: "lines+markers", name: "training", x: s.rq4.model_size.map((r) => r.K), y: s.rq4.model_size.map((r) => r.train_loglik_per_decision), line: { color: c.series[0], width: 2 }, marker: { size: 7 } },
            { type: "scatter", mode: "lines+markers", name: "held-out", x: s.rq4.model_size.map((r) => r.K), y: s.rq4.model_size.map((r) => r.heldout_loglik_per_decision), line: { color: c.series[1], width: 2 }, marker: { size: 7 } },
          ]} layout={() => ({ xaxis: { title: { text: "number of hidden states K" }, dtick: 1 }, yaxis: { title: { text: "log-likelihood per decision" } } })} />
          <Legend items={[["training", "var(--s1)"], ["held-out", "var(--s2)"]]} />
        </Panel>
      </div>
    );
  }
  if (id === "RQ1-SYN") {
    return (
      <Panel title="Hands to identify a state: theory vs simulation" sub="Predicted log(19·(S−1)) / KL(true ‖ nearest alternative) against the simulated median.">
        <Plot height={280} deps={[id]} data={(c) => [{ type: "scatter", mode: "markers+text", x: s.rq1.identification.map((r) => r.predicted_hands), y: s.rq1.identification.map((r) => r.median_hands_simulated),
          text: s.rq1.identification.map((r) => r.state), textposition: "top center", marker: { color: c.series[0], size: 10 }, hovertemplate: "%{text}: predicted %{x:.0f}, simulated %{y:.0f}<extra></extra>" },
          { type: "scatter", mode: "lines", x: [1, 400], y: [1, 400], line: { color: c.muted, dash: "dot" }, hoverinfo: "skip" }]}
          layout={() => ({ xaxis: { type: "log", title: { text: "predicted hands" } }, yaxis: { type: "log", title: { text: "simulated median hands" } }, showlegend: false })} />
        <p className="note">{fmt(s.rq1.identification.length, 0)} states; KL rates per pair are in kl_rates.csv.</p>
      </Panel>
    );
  }
  return null;
}
