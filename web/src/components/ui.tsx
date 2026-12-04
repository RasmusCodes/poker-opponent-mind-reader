import React from "react";
import { Row, fmt } from "../data";
import { Colors, baseLayout, readColors, useThemeTick } from "../theme";

export function Plot(props: { data: (c: Colors) => object[]; layout?: (c: Colors) => Record<string, any>; height?: number; deps: unknown[] }) {
  const ref = React.useRef<HTMLDivElement>(null);
  const tick = useThemeTick();
  React.useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const c = readColors();
    void Plotly.react(el, props.data(c), baseLayout(c, props.layout ? props.layout(c) : {}),
      { displayModeBar: false, responsive: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, ...props.deps]);
  React.useEffect(() => () => { if (ref.current) Plotly.purge(ref.current); }, []);
  return <div ref={ref} style={{ height: props.height ?? 300, width: "100%" }} />;
}

export function Panel(props: { title: string; sub?: React.ReactNode; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="panel">
      <div className="ph"><span className="pt">{props.title}</span>{props.right}</div>
      {props.sub ? <div className="ps" style={{ marginBottom: 6 }}>{props.sub}</div> : null}
      {props.children}
    </div>
  );
}

export function Kpi(props: { label: string; value: React.ReactNode; note?: string }) {
  return <div className="panel kpi"><span className="l">{props.label}</span><span className="v">{props.value}</span>{props.note ? <span className="ps">{props.note}</span> : null}</div>;
}

export function KindBadge({ kind }: { kind: string }) {
  const map: Record<string, [string, string]> = {
    synthetic: ["syn", "Synthetic"], historical: ["hist", "Historical"], "historical-oos": ["hist", "Historical · out of sample"],
    analytic: ["ana", "Analytic"],
  };
  const [cls, label] = map[kind] ?? ["", kind];
  return <span className={`badge ${cls}`}>{label}</span>;
}

// one verdict ("supported") or several ("H7 supported; H8 not supported"): green only if every part is supported
const verdictClass = (part: string) =>
  part.includes("opposite") ? "opp" : part.includes("not ") ? "no" : part.includes("supported") ? "yes" : part.includes("exploratory") ? "exp" : "no";

export function Verdict({ v }: { v: string | null | undefined }) {
  if (!v) return null;
  const parts = v.toLowerCase().split(";").map((p) => verdictClass(p.trim()));
  const cls = parts.every((c) => c === "yes") ? "yes" : parts.includes("opp") ? "opp" : parts.every((c) => c === "exp") ? "exp" : "no";
  return <span className={`verdict ${cls}`}>{v}</span>;
}

export interface Col { key: string; label: string; num?: boolean; digits?: number; render?: (r: Row) => React.ReactNode }

export function Table(props: { rows: Row[]; cols: Col[]; onRow?: (r: Row, i: number) => void; selected?: number; max?: number }) {
  const rows = props.max ? props.rows.slice(0, props.max) : props.rows;
  return (
    <div className="scroll">
      <table className="t">
        <thead><tr>{props.cols.map((c) => <th key={c.key} className={c.num ? "n" : ""}>{c.label}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={(props.onRow ? "click " : "") + (props.selected === i ? "sel" : "")} onClick={() => props.onRow && props.onRow(r, i)}>
              {props.cols.map((c) => <td key={c.key} className={c.num ? "n" : ""}>{c.render ? c.render(r) : fmt(r[c.key], c.digits ?? 3)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A collapsible table view under a chart: the accessible alternative to reading values off colours. */
export function TableView(props: { rows: Row[]; cols: Col[]; label?: string }) {
  return <details className="tbl"><summary>{props.label ?? "Show the numbers"}</summary><Table rows={props.rows} cols={props.cols} /></details>;
}

export function Slider(props: { label: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void; show?: (v: number) => string }) {
  return (
    <div className="ctl">
      <label>{props.label}</label>
      <input type="range" min={props.min} max={props.max} step={props.step} value={props.value} onChange={(e) => props.onChange(Number(e.target.value))} />
      <span className="val">{props.show ? props.show(props.value) : props.value}</span>
    </div>
  );
}

export function Select(props: { label: string; value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <div className="ctl">
      <label>{props.label}</label>
      <select value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        {props.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
    </div>
  );
}

export function Legend(props: { items: [string, string][] }) {
  return <div className="legend">{props.items.map(([label, color]) => <span key={label}><i style={{ background: color }} />{label}</span>)}</div>;
}

export function useData<T>(loader: () => Promise<T>): { data: T | null; error: string | null } {
  const [state, setState] = React.useState<{ data: T | null; error: string | null }>({ data: null, error: null });
  React.useEffect(() => {
    let live = true;
    loader().then((d) => live && setState({ data: d, error: null })).catch((e: Error) => live && setState({ data: null, error: e.message }));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return state;
}

export function Loading({ error }: { error?: string | null }) {
  return error ? <div className="err">Could not load data: {error}</div> : <div className="boot">Loading…</div>;
}

export function download(name: string, text: string, type = "application/json") {
  const blob = new Blob([text], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

export function toCSV(rows: Row[]): string {
  if (!rows.length) return "";
  const cols: string[] = [];
  rows.forEach((r) => Object.keys(r).forEach((k) => { if (!cols.includes(k)) cols.push(k); }));
  const esc = (v: unknown) => {
    const s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n");
}

const SUIT: Record<string, string> = { c: "♣", d: "♦", h: "♥", s: "♠" };
export function Card({ c }: { c: string | null }) {
  if (!c) return <span className="card back">?</span>;
  const red = c[1] === "h" || c[1] === "d";
  return <span className={`card ${red ? "r" : "b"}`}>{c[0]}{SUIT[c[1]] ?? c[1]}</span>;
}
