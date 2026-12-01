// Loading the exported JSON (web/public/data, written by `python -m mindreader.export.web`).
export type Row = Record<string, any>;

const cache = new Map<string, Promise<any>>();

export function load<T = any>(name: string): Promise<T> {
  let p = cache.get(name);
  if (!p) {
    p = fetch(`data/${name}`).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    });
    cache.set(name, p);
  }
  return p as Promise<T>;
}

export interface Experiment {
  experiment_id: string; title: string; research_question: string; data_kind: string; headline: string;
  verdict: string | null; created: string; git_commit: string | null; metrics: Row; tables: Record<string, string>;
}

export interface Meta {
  title: string; version: string; model_version: string; generated: string; git_commit: string | null; repo: string;
  experiments: Experiment[]; provenance: Row;
}

export const fmt = (v: unknown, d = 3): string => {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v === "number") {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
    return v.toFixed(d);
  }
  return String(v);
};
export const pct = (v: number | null | undefined, d = 1): string => (v === null || v === undefined || !isFinite(v) ? "–" : `${(100 * v).toFixed(d)}%`);
export const signed = (v: number, d = 4): string => (v >= 0 ? "+" : "") + v.toFixed(d);
