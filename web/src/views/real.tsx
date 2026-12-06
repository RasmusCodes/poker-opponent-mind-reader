import React from "react";
import { Row, fmt, load, pct, signed } from "../data";
import { KindBadge, Legend, Loading, Panel, Plot, Select, Table, TableView, Verdict, useData } from "../components/ui";
import type { Col } from "../components/ui";
import { betaInterval } from "../engine/beta";

interface RealData {
  player_profiles?: { player: string; stats: Record<string, Record<string, [number, number]>> }[];
  stabilisation: Row[]; cells: Row[]; reliability_curves: Row[]; model_scores: Row[]; comparisons: Row[]; hmm_states: Row[];
  calibration: Row[]; lambda_curve: Row[]; cold_scores: Row[]; hybrid: Row[]; hybrid_decomposition?: Row[]; decomposition_windows?: Row[];
  fixed_share?: { shares: Row[]; history: Row[]; differences: Row[]; structure: Row[] };
  fixed_type?: { comparisons: Row[]; models: Row[]; history: Row[]; windows: Row[]; rho_grid: Row[]; by_window: Row[]; structure: Row[] };
  tilt: Row[]; tilt_comparisons: Row[];
  records: Record<string, Row | null>; timelines?: { model: string; profiles: Row[]; timelines: { player: string; hands: number; t: number[]; post: number[][] }[] };
}
interface PluData { players: Row[]; by_street: Row[]; record: Row | null }

const STAT_LABEL: Record<string, string> = {
  vpip: "VPIP (plays the hand)", pfr: "PFR (raises preflop)", three_bet: "3-bet vs an open", fold_to_three_bet: "folds to a 3-bet",
  flop_cbet: "flop c-bet", fold_to_flop_bet: "folds to a flop bet", raise_flop_bet: "raises a flop bet", river_bet_checked_to: "bets the river when checked to",
};
const FAMILY_ORDER = ["population", "frequency", "leaf_frequency", "static", "forgetting", "mixture", "hmm", "logistic"];
const VARIANT_LABEL: Record<string, string> = {
  switching: "earlier hands + this hand so far (as tested)",
  across_hands_only: "earlier hands only",
  within_hand_only: "this hand only (resets each hand)",
  fixed_type: "no switching (one state per player)",
};
const withCi = (v: number | null | undefined, c: number[] | null | undefined) =>
  v === null || v === undefined ? "–" : (
    <span>{signed(v, 4)}{c && <><br /><span style={{ fontSize: 11, color: "var(--muted)" }}>{signed(c[0], 4)} to {signed(c[1], 4)}</span></>}</span>
  );
// share of the hybrid's gain kept by a restricted variant (the full hybrid is the reference, 100% by definition)
const withShare = (v: number | null | undefined, c: number[] | null | undefined) =>
  v === null || v === undefined ? "–" : (
    <span>{pct(v, 0)}<br /><span style={{ fontSize: 11, color: "var(--muted)" }}>{v === 1 ? "reference" : c ? `${pct(c[0], 0)} to ${pct(c[1], 0)}` : ""}</span></span>
  );

export function RealData() {
  const { data, error } = useData<RealData>(() => load<RealData>("real.json"));
  const plu = useData<PluData>(() => load<PluData>("pluribus.json"));
  if (!data) return <Loading error={error} />;
  return <RealInner d={data} plu={plu.data} />;
}

function ProfileCard({ d, player }: { d: RealData; player: string | undefined }) {
  const prof = d.player_profiles?.find((p) => p.player === player);
  if (!prof) return null;
  const rows = d.stabilisation.map((s) => {
    const per = prof.stats[s.statistic] ?? {};
    const k = Object.values(per).reduce((acc, v) => acc + v[0], 0);
    const n = Object.values(per).reduce((acc, v) => acc + v[1], 0);
    const prior = { a: s.prior_mean * s.n_star, b: (1 - s.prior_mean) * s.n_star };
    const post = { a: prior.a + k, b: prior.b + n - k };
    const [lo, hi] = betaInterval(post, 0.9);
    return { statistic: STAT_LABEL[s.statistic] ?? s.statistic, k, n, raw: n ? k / n : null, mean: post.a / (post.a + post.b), lo, hi,
      pool: s.prior_mean, weight: n / (n + s.n_star) };
  });
  return (
    <Panel title={`Profile of the selected player (${prof.player.slice(0, 10)}…), all six days`} sub="Posterior mean and 90% interval with the pool's empirical-Bayes prior (strength n*); weight = share of the estimate that comes from the player's own data.">
      <div className="grid g2">
        <Plot height={300} deps={[player]} data={(c) => [
          { type: "scatter", mode: "markers", name: "pool mean", y: rows.map((r) => r.statistic), x: rows.map((r) => r.pool), marker: { color: c.muted, symbol: "line-ns-open", size: 14, line: { width: 2 } }, hovertemplate: "pool %{x:.3f}<extra></extra>" },
          { type: "scatter", mode: "markers", name: "player", y: rows.map((r) => r.statistic), x: rows.map((r) => r.mean),
            error_x: { type: "data", symmetric: false, array: rows.map((r) => r.hi - r.mean), arrayminus: rows.map((r) => r.mean - r.lo), color: c.series[0], thickness: 1.5 },
            marker: { color: c.series[0], size: 9 }, hovertemplate: "%{y}: %{x:.3f}<extra></extra>" },
        ]} layout={() => ({ xaxis: { range: [0, 1], title: { text: "frequency" }, tickformat: ".0%" }, margin: { l: 190, r: 14, t: 6, b: 40 } })} />
        <Table rows={rows} cols={[{ key: "statistic", label: "statistic" }, { key: "k", label: "yes", num: true, digits: 0 }, { key: "n", label: "opps", num: true, digits: 0 },
          { key: "raw", label: "raw", num: true, render: (r) => pct(r.raw) }, { key: "mean", label: "posterior", num: true, render: (r) => pct(r.mean) },
          { key: "ci", label: "90% interval", num: true, render: (r) => `${pct(r.lo)} – ${pct(r.hi)}` }, { key: "weight", label: "own weight", num: true, render: (r) => pct(r.weight, 0) }]} />
      </div>
      <Legend items={[["player (posterior, 90% interval)", "var(--s1)"], ["pool mean", "var(--muted)"]]} />
    </Panel>
  );
}

// EXP-FIXED-SHARE: the checks drawn in the chart (the rest are in the tables)
const FS_DRAWN = ["as tested", "HMMs swapped", "thinned histories", "states fitted as fixed types"];
const shareCi = (v: number | null | undefined, c: number[] | null | undefined) =>
  v === null || v === undefined ? "–" : (
    <span>{pct(v, 0)}{c && <><br /><span style={{ fontSize: 11, color: "var(--muted)" }}>{pct(c[0], 0)} to {pct(c[1], 0)}</span></>}</span>
  );
const fsLow = (r: Row) => String(r.players_from).startsWith("$0.10");
const fsLabel = (r: Row): string => {
  const who = fsLow(r) ? "$0.10/$0.25" : String(r.players_from).replace(", ", " ");
  if (r.group === "as tested") return `as tested · ${who}`;
  if (r.group === "HMMs swapped") return `other stake's states · ${who}`;
  if (r.group === "states fitted as fixed types") return `states fitted as types · ${who}`;
  if (r.group === "thinned histories") return `${String(r.detail).split(" ")[0]} of hands kept · ${String(r.detail).split(", ")[1] ?? ""}`;
  return `${r.group} · ${who} · ${r.detail}`;
};
const FS_COLS: Col[] = [
  { key: "group", label: "check" },
  { key: "players_from", label: "players scored" },
  { key: "hmm_from", label: "states from" },
  { key: "detail", label: "detail" },
  { key: "hybrid_minus_static", label: "hybrid minus static", num: true, render: (r: Row) => withCi(r.hybrid_minus_static, r.hybrid_ci95) },
  { key: "fixed_minus_static", label: "fixed type minus static", num: true, render: (r: Row) => withCi(r.fixed_minus_static, r.fixed_ci95) },
  { key: "switching_minus_fixed", label: "switching minus fixed type", num: true, render: (r: Row) => withCi(r.switching_minus_fixed, r.switching_minus_fixed_ci95) },
  { key: "share_fixed", label: "share kept by the fixed type", num: true, render: (r: Row) => shareCi(r.share_fixed, r.share_ci95) },
];

function FixedSharePanel({ d }: { d: RealData }) {
  const fs = d.fixed_share;
  const rec = d.records["EXP-FIXED-SHARE"];
  if (!fs || fs.shares.length === 0 || !rec) return null;
  const listed = fs.shares.filter((r) => FS_DRAWN.includes(r.group) && (r.group !== "states fitted as fixed types" || String(r.detail).startsWith("rho 0.5")));
  // a share means nothing where the fixed type is worse than static: such rows stay in the table only
  const drawn = listed.filter((r) => r.fixed_minus_static < 0);
  const left = listed.filter((r) => !(r.fixed_minus_static < 0));
  const labels = drawn.map(fsLabel);
  const m = (rec.metrics ?? {}) as Record<string, number>;
  const p = (v: number | undefined) => (typeof v === "number" ? pct(v, 0) : "–");
  const n4 = (v: number | undefined) => (typeof v === "number" ? Math.abs(v).toFixed(4) : "–");
  const pts = (k: string) => (typeof m[k] === "number" ? signed(100 * m[k], 0) : "–");
  const xlo = Math.min(0, ...drawn.map((r) => r.share_ci95[0])) - 0.05;
  const xhi = Math.max(1, ...drawn.map((r) => r.share_ci95[1])) + 0.05;
  const trace = (c: { series: string[]; surface: string }, low: boolean) => {
    const rows = drawn.filter((r) => fsLow(r) === low);
    const color = low ? c.series[0] : c.series[1];
    return {
      type: "scatter", mode: "markers", name: low ? "$0.10/$0.25 players" : "$0.25/$0.50 players",
      x: rows.map((r) => r.share_fixed), y: rows.map(fsLabel),
      error_x: { type: "data", symmetric: false, array: rows.map((r) => r.share_ci95[1] - r.share_fixed),
        arrayminus: rows.map((r) => r.share_fixed - r.share_ci95[0]), color, thickness: 2, width: 0 },
      marker: { size: 10, color, line: { color: c.surface, width: 2 } },
      text: rows.map((r) => `95% CI ${pct(r.share_ci95[0], 0)} to ${pct(r.share_ci95[1], 0)}; ${r.players} players, ${Number(r.test_decisions).toLocaleString()} test decisions`),
      hovertemplate: "%{y}: %{x:.0%}<br>%{text}<extra></extra>",
    };
  };
  return (
    <div style={{ marginTop: 14 }}>
      <Panel title="Why one fixed state kept less of the gain at $0.10/$0.25" sub={<span>Exploratory: designed after the H7-H9 result, not
        pre-registered. Share of the hybrid's gain over the static model that one fixed state per player keeps, with 95% intervals that
        resample players. <KindBadge kind="historical-oos" /></span>}>
        <p className="ps" style={{ margin: "2px 0 8px" }}>{rec.headline}</p>
        <Plot height={70 + drawn.length * 28} deps={[d]} data={(c) => [trace(c, true), trace(c, false)]}
          layout={(c) => ({
            xaxis: { range: [xlo, xhi], tickformat: ".0%", title: { text: "share of the hybrid's gain kept by one fixed state per player" }, zeroline: false },
            yaxis: { type: "category", categoryorder: "array", categoryarray: labels, autorange: "reversed", automargin: true },
            shapes: [0, 1].map((x) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: c.axis, width: 1 } })),
            margin: { l: 10, r: 18, t: 6, b: 44 }, showlegend: false, hovermode: "closest",
          })} />
        <Legend items={[["$0.10/$0.25 players", "var(--s1)"], ["$0.25/$0.50 players", "var(--s2)"]]} />
        {left.length > 0 && (
          <p className="note">Not drawn: {left.map(fsLabel).join("; ")}. There the fixed type was worse than the static model, so a share
            of the gain means nothing; the table has the differences.</p>
        )}
        <p className="ps" style={{ margin: "6px 0 8px" }}>
          Reading (exploratory). Against 7-18 July the gap is clear: {pts("share_diff_25_minus_w23")} points (95% CI
          {" "}{pts("share_diff_25_minus_w23_ci_lo")} to {pts("share_diff_25_minus_w23_ci_hi")}). Against 1-6 July, with 33 players, it is
          not: {pts("share_diff_25_minus_w1")} points ({pts("share_diff_25_minus_w1_ci_lo")} to {pts("share_diff_25_minus_w1_ci_hi")}). The gap
          is in the pooling part: one fixed state gains {n4(m.pooling_25)} nats per decision over static at $0.10/$0.25 against
          {" "}{n4(m.pooling_w23)} on 7-18 July, while switching adds about the same at both ({n4(m.switching_25)} and {n4(m.switching_w23)}).
          Two things go with a small pooling part. Long histories: $0.10/$0.25 players have about twice as many decisions each before the
          test days. Keeping 40% of their hands raises the share to {p(m.thin40_share_mean)}, keeping 20% to {p(m.thin20_share_mean)}, and
          within each stake the players with the longest histories gain least from the fixed type. A likely reason, not tested directly:
          one fixed state shifts every decision the same way, and a long history already shows that shift in the player's own statistics.
          The tilt: ρ = 0.5 was chosen on validation for the switching hybrid. Chosen for the fixed type it is 0.25 at both stakes, and one
          fixed state then keeps {p(m.rho_share_25)} of the gain at $0.10/$0.25 and {p(m.rho_share_w23)} on 7-18 July. The {p(m.share_fixed_25)} itself
          is fragile: with the HMM refitted from two other EM seeds it was {p(m.seed_share_25_min)} and {p(m.seed_share_25_max)}.
        </p>
        <Table rows={listed} cols={FS_COLS} />
        <TableView rows={fs.shares} cols={FS_COLS} label="Every check, including other EM seeds and rho chosen on validation" />
        <TableView rows={fs.history} label="Players split into thirds by their decisions before the test days" cols={[
          { key: "stake", label: "players" }, { key: "third", label: "third", num: true, digits: 0 },
          { key: "players", label: "players", num: true, digits: 0 },
          { key: "pre_test_decisions_median", label: "decisions before the test days (median)", num: true, digits: 0 },
          { key: "fixed_minus_static", label: "fixed type minus static", num: true, render: (r) => withCi(r.fixed_minus_static, r.fixed_ci95) },
          { key: "switching_minus_fixed", label: "switching minus fixed type", num: true, render: (r) => withCi(r.switching_minus_fixed, r.switching_minus_fixed_ci95) },
          { key: "share_fixed", label: "share kept by the fixed type", num: true, render: (r) => shareCi(r.share_fixed, r.share_ci95) }]} />
        <TableView rows={fs.differences} label="Differences between the stakes" cols={[
          { key: "comparison", label: "comparison" },
          { key: "share_fixed", label: "share kept", num: true, render: (r) => <span>{signed(100 * r.share_fixed, 0)} points<br /><span style={{ fontSize: 11, color: "var(--muted)" }}>{signed(100 * r.share_fixed_ci95[0], 0)} to {signed(100 * r.share_fixed_ci95[1], 0)}</span></span> },
          { key: "fixed_minus_static", label: "fixed type minus static", num: true, render: (r) => withCi(r.fixed_minus_static, r.fixed_minus_static_ci95) },
          { key: "switching_minus_fixed", label: "switching minus fixed type", num: true, render: (r) => withCi(r.switching_minus_fixed, r.switching_minus_fixed_ci95) }]} />
        <TableView rows={fs.structure} label="How much of each HMM's state signal lies between players" cols={[
          { key: "hmm", label: "HMM" }, { key: "players", label: "players", num: true, digits: 0 },
          { key: "between_player_share", label: "between-player share", num: true, render: (r) => pct(r.between_player_share, 0) },
          { key: "modal_state_share", label: "time in a player's main state", num: true, render: (r) => pct(r.modal_state_share, 0) },
          { key: "median_expected_duration_hands", label: "median state duration (hands)", num: true, digits: 0 }]} />
      </Panel>
    </div>
  );
}

// REP-FIXED-200NL (H10-H13): the fixed type with its own tilt on a third stake, next to the exploratory values it tests
const FT_MODEL: Record<string, string> = {
  switching: "switching hybrid, ρ 0.5 (H10)",
  "fixed_0.25": "one fixed state per player, ρ 0.25 (H11)",
  fixed_type: "one fixed state per player, ρ 0.5",
  across_hands_only: "earlier hands only, ρ 0.5",
  within_hand_only: "this hand only, ρ 0.5",
  hmm: "HMM alone",
};
const FT_RULES: [string, string][] = [
  ["H10", "the hybrid beats the static model (interval below zero, at least 0.002)"],
  ["H11", "with ρ 0.25 one fixed state keeps at least 75% of the gain (lower end of the interval at least 50%)"],
  ["H12", "for the fixed type, ρ 0.25 predicts better than ρ 0.5 (interval below zero)"],
  ["H13", "players with the longest histories gain less from pooling than those with the shortest (interval above zero)"],
];

function FixedTypePanel({ d }: { d: RealData }) {
  const rec = d.records["REP-FIXED-200NL"];
  const ft = d.fixed_type;
  if (!rec || !ft) return null;
  const m = (rec.metrics ?? {}) as Record<string, any>;
  const gain = typeof m.ci_hi === "number" && m.ci_hi < 0;
  const fsr = d.fixed_share?.shares ?? [];
  const pick = (group: string, from: string) => fsr.find((r) => r.group === group && r.players_from === from);
  const settings: { label: string; r25?: Row; r50?: Row }[] = [
    ["$0.10/$0.25, 5-6 July", "$0.10/$0.25, 5-6 July"], ["$0.25/$0.50, 5-6 July", "$0.25/$0.50, 5-6 July"],
    ["$0.25/$0.50, 7-18 July", "$0.25/$0.50, 7-18 July"]].map(([label, from]) => ({
    label: `${label} (exploratory)`, r25: pick("rho chosen on validation", from), r50: pick("as tested", from) }));
  const rows: { label: string; v25: number | null; c25: number[] | null; v50: number | null; c50: number[] | null }[] = settings.map((s) => ({
    label: s.label, v25: s.r25?.share_fixed ?? null, c25: s.r25?.share_ci95 ?? null, v50: s.r50?.share_fixed ?? null, c50: s.r50?.share_ci95 ?? null }));
  if (gain) rows.push({ label: "$1/$2, 1-18 July (pre-registered)", v25: m.share_fixed_rho025, c25: [m.share_ci_lo, m.share_ci_hi],
    v50: m.share_fixed_rho05, c50: [m.share_fixed_rho05_ci_lo, m.share_fixed_rho05_ci_hi] });
  const shown = rows.filter((r) => r.v25 !== null && r.c25);
  const lows = shown.flatMap((r) => [r.c25?.[0] ?? 0, r.c50?.[0] ?? 0]);
  const highs = shown.flatMap((r) => [r.c25?.[1] ?? 1, r.c50?.[1] ?? 1]);
  const xlo = Math.max(-0.6, Math.min(0, ...lows)) - 0.05;
  const xhi = Math.min(1.6, Math.max(1, ...highs)) + 0.05;
  const trace = (c: { series: string[]; surface: string }, which: 25 | 50) => {
    const color = which === 25 ? c.series[0] : c.series[1];
    const v = shown.map((r) => (which === 25 ? r.v25 : r.v50));
    const ci = shown.map((r) => (which === 25 ? r.c25 : r.c50) ?? [NaN, NaN]);
    return {
      type: "scatter", mode: "markers", name: which === 25 ? "ρ 0.25" : "ρ 0.5", y: shown.map((r) => r.label), x: v,
      error_x: { type: "data", symmetric: false, array: v.map((x, i) => (x === null ? 0 : ci[i][1] - x)),
        arrayminus: v.map((x, i) => (x === null ? 0 : x - ci[i][0])), color, thickness: 2, width: 0 },
      marker: { size: 10, color, symbol: which === 25 ? "circle" : "diamond", line: { color: c.surface, width: 2 } },
      text: ci.map((c2) => `95% CI ${pct(c2[0], 0)} to ${pct(c2[1], 0)}`),
      hovertemplate: `%{y}, ρ ${which === 25 ? "0.25" : "0.5"}: %{x:.0%}<br>%{text}<extra></extra>`,
    };
  };
  return (
    <div style={{ marginTop: 14 }}>
      <Panel title="The fixed type with its own tilt, on a third stake ($1/$2)" sub={<span>Pre-registered (H10-H13) before the $1/$2 hands
        were downloaded; it tests what the exploratory analysis above suggested. <KindBadge kind="historical-oos" /></span>}>
        <p className="ps" style={{ margin: "2px 0 6px" }}>{rec.headline}</p>
        <div className="tags" style={{ margin: "4px 0 8px", display: "flex", flexWrap: "wrap", gap: 8 }}>
          {FT_RULES.map(([h]) => <span key={h}><span className="badge">{h}</span> <Verdict v={m[h]} /></span>)}
        </div>
        <ul className="ps" style={{ margin: "0 0 8px 18px", padding: 0 }}>
          {FT_RULES.map(([h, rule]) => <li key={h}><b>{h}</b>: {rule}.</li>)}
        </ul>
        {shown.length > 0 && (
          <>
            <Plot height={70 + shown.length * 34} deps={[d]} data={(c) => [trace(c, 25), trace(c, 50)]}
              layout={(c) => ({
                xaxis: { range: [xlo, xhi], tickformat: ".0%", title: { text: "share of the hybrid's gain kept by one fixed state per player" }, zeroline: false },
                yaxis: { type: "category", categoryorder: "array", categoryarray: shown.map((r) => r.label), autorange: "reversed", automargin: true },
                shapes: [
                  ...[0, 1].map((x) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: c.axis, width: 1 } })),
                  { type: "line", x0: 0.75, x1: 0.75, yref: "paper", y0: 0, y1: 1, line: { color: c.axis, width: 1, dash: "dot" } },
                ],
                margin: { l: 10, r: 18, t: 6, b: 44 }, showlegend: false, hovermode: "closest",
              })} />
            <Legend items={[["ρ 0.25, the fixed type's own tilt (circle)", "var(--s1)"], ["ρ 0.5, borrowed from the switching hybrid (diamond)", "var(--s2)"]]} />
            <p className="note">Dotted line: H11's 75% threshold. The exploratory rows chose ρ 0.25 on the same data they score; the $1/$2 row
              fixed it in advance.{gain ? "" : " The $1/$2 row is not drawn: without a clear gain over static, a share of it means nothing."}</p>
          </>
        )}
        <Table rows={ft.models} cols={[
          { key: "model", label: "model", render: (r) => FT_MODEL[r.model] ?? r.model },
          { key: "test_log_loss", label: "test log-loss", num: true, digits: 4 },
          { key: "mean_diff", label: "minus static", num: true, render: (r) => withCi(r.mean_diff, r.ci95) },
          { key: "share_of_gain", label: "share of the gain kept", num: true, render: (r) => (r.share_of_gain === null || r.share_of_gain === undefined ? "–" : withShare(r.share_of_gain, r.share_ci95)) }]} />
        <TableView rows={ft.history} label="Players split into thirds by history (decisions in the window's training and validation days)" cols={[
          { key: "rho", label: "fixed type ρ", num: true, digits: 2 }, { key: "third", label: "third", num: true, digits: 0 },
          { key: "units", label: "player-windows", num: true, digits: 0 },
          { key: "history_median", label: "history (median decisions)", num: true, digits: 0 },
          { key: "pooling", label: "pooling: fixed type minus static", num: true, render: (r) => signed(r.pooling, 4) }]} />
        <TableView rows={ft.windows} label="Windows and cohorts" cols={[
          { key: "window", label: "window" }, { key: "days", label: "days" },
          { key: "eligible", label: "eligible warm players", num: true, digits: 0 },
          { key: "warm_players", label: "warm cohort", num: true, digits: 0 },
          { key: "hmm_players", label: "HMM training players", num: true, digits: 0 },
          { key: "test_decisions", label: "test decisions", num: true, digits: 0 }]} />
        <TableView rows={ft.rho_grid} label="The tilt ρ on the validation and test days (secondary)" cols={[
          { key: "model", label: "model" }, { key: "rho", label: "ρ", num: true, digits: 2 },
          { key: "val_log_loss", label: "validation", num: true, digits: 5 }, { key: "test_log_loss", label: "test", num: true, digits: 5 }]} />
        <TableView rows={ft.by_window} label="Each window on its own (secondary)" cols={[
          { key: "window", label: "window" }, { key: "model", label: "model", render: (r) => FT_MODEL[r.model] ?? r.model },
          { key: "mean_diff", label: "minus static", num: true, render: (r) => withCi(r.mean_diff, r.ci95) },
          { key: "share_of_gain", label: "share of the gain kept", num: true, render: (r) => (r.share_of_gain === null || r.share_of_gain === undefined ? "–" : withShare(r.share_of_gain, r.share_ci95)) },
          { key: "players", label: "players", num: true, digits: 0 }]} />
        <TableView rows={ft.structure} label="How much of each window's state signal lies between players" cols={[
          { key: "window", label: "window" }, { key: "players", label: "players", num: true, digits: 0 },
          { key: "between_player_share", label: "between-player share", num: true, render: (r) => pct(r.between_player_share, 0) },
          { key: "modal_state_share", label: "time in a player's main state", num: true, render: (r) => pct(r.modal_state_share, 0) },
          { key: "median_expected_duration_hands", label: "median state duration (hands)", num: true, digits: 0 }]} />
      </Panel>
    </div>
  );
}

function RealInner({ d, plu }: { d: RealData; plu: PluData | null }) {
  const [stat, setStat] = React.useState("vpip");
  const [player, setPlayer] = React.useState(0);
  const sel = (d.records["RQ2-REAL"]?.config?.selected ?? {}) as Record<string, string>;
  const scores = d.model_scores.slice().sort((a, b) => FAMILY_ORDER.indexOf(a.family) - FAMILY_ORDER.indexOf(b.family));
  const chosen = scores.filter((r) => ["population", "frequency", "leaf_frequency", "logistic"].includes(r.model) || Object.values(sel).includes(r.model));
  const curves = d.reliability_curves.filter((r) => r.statistic === stat);
  const st = d.stabilisation.find((r) => r.statistic === stat);
  const tl = d.timelines;
  const profs = tl?.profiles ?? [];
  const line = tl?.timelines[player];
  const rep = d.records["REP-HYBRID-50NL"];
  const dec = d.records["REP-DECOMP-50NL"];
  const vOrder = Object.keys(VARIANT_LABEL);
  const decomp = (d.hybrid_decomposition ?? []).slice().sort((a, b) => vOrder.indexOf(a.variant) - vOrder.indexOf(b.variant));
  const hasJul = decomp.some((r) => r.jul_diff !== undefined && r.jul_diff !== null);
  return (
    <div>
      <h2>Real players: HandHQ PokerStars $0.10/$0.25, 6-max, July 2009</h2>
      <p className="lede">
        Parameters were fitted on 1-3 July, hyper-parameters chosen on 4 July and every model scored once on 5-6 July, as fixed in the
        pre-registration. Warm cohort: 300 players with at least 300 hands in both the training and the test period. Cold cohort: 300
        players never seen before the test period.
      </p>

      <h3>RQ2-RQ4 · which model predicts a real player's next action best?</h3>
      <div className="grid g2">
        <Panel title="Test-period log-loss (nats per decision)" sub="Lower is better. Selected configurations of each family plus the fixed baselines.">
          <Plot height={300} deps={[d]} data={(c) => [
            { type: "bar", orientation: "h", name: "warm cohort", y: chosen.map((r) => r.model), x: chosen.map((r) => r.test_log_loss), marker: { color: c.series[0] }, hovertemplate: "%{y}: %{x:.4f}<extra>warm</extra>" },
            { type: "bar", orientation: "h", name: "cold cohort (new players)", y: chosen.map((r) => r.model), x: chosen.map((r) => r.cold_test_log_loss), marker: { color: c.series[1] }, hovertemplate: "%{y}: %{x:.4f}<extra>cold</extra>" },
          ]} layout={() => ({ barmode: "group", xaxis: { range: [0.55, 0.86], title: { text: "log-loss" } }, margin: { l: 140, r: 14, t: 6, b: 40 } })} />
          <Legend items={[["warm cohort", "var(--s1)"], ["cold cohort", "var(--s2)"]]} />
          <TableView rows={scores} cols={[{ key: "model", label: "model" }, { key: "val_log_loss", label: "validation", num: true, digits: 4 },
            { key: "test_log_loss", label: "test (warm)", num: true, digits: 4 }, { key: "cold_test_log_loss", label: "test (cold)", num: true, digits: 4 },
            { key: "test_accuracy", label: "top-1 acc.", num: true, digits: 3 }]} label="All configurations" />
        </Panel>
        <Panel title="Pre-registered comparisons" sub="Mean difference in log-loss (negative = first model better), 95% cluster-bootstrap interval over players, Holm-adjusted p.">
          <Table rows={d.comparisons} cols={[
            { key: "comparison", label: "comparison" },
            { key: "mean_diff", label: "Δ", num: true, render: (r) => signed(r.mean_diff) },
            { key: "ci", label: "95% CI", num: true, render: (r) => { const c = typeof r.ci95 === "string" ? JSON.parse(r.ci95) : r.ci95; return `${signed(c[0])} … ${signed(c[1])}`; } },
            { key: "p_holm", label: "p (Holm)", num: true, render: (r) => (r.p_holm === null || r.p_holm === undefined ? "–" : fmt(r.p_holm, 4)) },
            { key: "verdict", label: "verdict", render: (r) => (r.verdict ? <Verdict v={r.verdict} /> : <span className="ps">extra</span>) },
          ]} />
          <p className="note">Rows without a verdict are supplementary comparisons, not part of the pre-registered family.</p>
        </Panel>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title="Diagnostics: calibration on the test days" sub="Every (decision, action) pair binned by its predicted probability; a calibrated model follows the diagonal.">
          <Plot height={280} deps={[d]} data={(c) => {
            const models = Array.from(new Set(d.calibration.map((r) => r.model as string)));
            return [
              { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { color: c.muted, dash: "dot", width: 1 }, hoverinfo: "skip" },
              ...models.map((m, i) => {
                const rows = d.calibration.filter((r) => r.model === m);
                return { type: "scatter", mode: "lines+markers", name: m, x: rows.map((r) => r.mean_pred), y: rows.map((r) => r.observed),
                  line: { color: c.series[i], width: 2 }, marker: { size: 7 }, text: rows.map((r) => `${r.n.toLocaleString()} pairs`),
                  hovertemplate: `${m}: predicted %{x:.2f}, observed %{y:.2f} (%{text})<extra></extra>` };
              }),
            ];
          }} layout={() => ({ xaxis: { range: [0, 1], title: { text: "predicted probability" } }, yaxis: { range: [0, 1], title: { text: "observed frequency" } } })} />
          <Legend items={Array.from(new Set(d.calibration.map((r) => r.model as string))).map((m, i) => [m, `var(--s${i + 1})`] as [string, string])} />
        </Panel>
        <Panel title="RQ3 · how much memory?" sub="Static model with counts decaying by λ per hand: validation and test log-loss. λ = 1 is no forgetting.">
          <Plot height={260} deps={[d]} data={(c) => {
            const rows = d.lambda_curve.map((r): Row => ({ ...r, lam: r.lambda === null || r.lambda === undefined ? 1 : r.lambda })).filter((r) => r.family === "forgetting" || r.model === sel.static);
            rows.sort((a, b) => a.lam - b.lam);
            return [
              { type: "scatter", mode: "lines+markers", name: "validation", x: rows.map((r) => r.lam), y: rows.map((r) => r.val_log_loss), line: { color: c.series[0], width: 2 }, marker: { size: 8 } },
              { type: "scatter", mode: "lines+markers", name: "test", x: rows.map((r) => r.lam), y: rows.map((r) => r.test_log_loss), line: { color: c.series[1], width: 2 }, marker: { size: 8 } },
            ];
          }} layout={() => ({ xaxis: { title: { text: "λ (memory ≈ 1/(1−λ) hands)" } }, yaxis: { title: { text: "log-loss" } } })} />
          <Legend items={[["validation (4 July)", "var(--s1)"], ["test (5-6 July)", "var(--s2)"]]} />
        </Panel>
        <Panel title="Exploratory follow-ups" sub={<span>Not pre-registered. <KindBadge kind="historical-oos" /></span>}>
          <p className="ps" style={{ margin: "2px 0 6px" }}>{d.records["EXP-HYBRID"]?.headline}</p>
          <Table rows={d.hybrid} cols={[{ key: "rho", label: "ρ (state tilt)", num: true, digits: 2 }, { key: "val_log_loss", label: "validation", num: true, digits: 5 }, { key: "test_log_loss", label: "test", num: true, digits: 5 }]} />
          <p className="ps" style={{ margin: "10px 0 6px" }}>{d.records["EXP-TILT"]?.headline}</p>
          <Table rows={d.tilt} cols={[{ key: "condition", label: "previous hand" }, { key: "decisions", label: "decisions", num: true, digits: 0 },
            { key: "observed_aggression", label: "bet/raise rate", num: true, render: (r) => pct(r.observed_aggression) },
            { key: "predicted_aggression", label: "predicted", num: true, render: (r) => pct(r.predicted_aggression) },
            { key: "mean_residual_aggression", label: "residual", num: true, render: (r) => signed(r.mean_residual_aggression, 3) }]} />
        </Panel>
        {(rep || dec) && (
        <Panel title="The hybrid, tested again under its own plans" sub={<span>Pre-registered; each on hands no earlier analysis had used ($0.25/$0.50, then $1/$2). <KindBadge kind="historical-oos" /></span>}>
          {rep && (
            <div style={{ margin: "2px 0 4px", padding: "8px 10px", border: "1px solid var(--rule)", borderRadius: 8 }}>
              <div className="ps" style={{ fontFamily: "var(--mono)", marginBottom: 4 }}>Pre-registered replication on an untouched stake ($0.25/$0.50, 1-6 July) <Verdict v={rep.verdict} /></div>
              <div style={{ fontSize: 12.5 }}>{rep.headline}</div>
              {rep.metrics?.posthoc_players_better !== undefined && (
                <div className="ps" style={{ marginTop: 4 }}>
                  Only {rep.metrics.warm_players} players met the pre-registered rule (300+ hands in training and in test), so the
                  interval is wide. Post-hoc: {rep.metrics.posthoc_players_better} of {rep.metrics.warm_players} players were predicted
                  better (sign test p = {fmt(rep.metrics.posthoc_sign_test_p, 4)}), and leaving out any one player keeps the difference
                  between {signed(rep.metrics.posthoc_leave_one_out_min, 4)} and {signed(rep.metrics.posthoc_leave_one_out_max, 4)}.
                </div>
              )}
            </div>
          )}
          {dec && (
            <div style={{ margin: "10px 0 4px", padding: "8px 10px", border: "1px solid var(--rule)", borderRadius: 8 }}>
              <div className="ps" style={{ fontFamily: "var(--mono)", marginBottom: 4 }}>Pre-registered test of where the gain comes from ($0.25/$0.50, 7-18 July)</div>
              <div style={{ fontSize: 12.5 }}>{dec.headline}</div>
              <div className="tags" style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 8 }}>
                {["H7", "H8", "H9"].map((h) => <span key={h}><span className="badge">{h}</span> <Verdict v={dec.metrics?.[h]} /></span>)}
              </div>
              <div className="ps" style={{ marginTop: 4 }}>
                H7: the hybrid beats the static model again (interval below zero, at least 0.002). H8: earlier hands alone keep at
                least three quarters of the gain (lower end of the 95% interval). H9: switching beats one fixed state per player, and
                at least half of the gain needs it. Two 6-day windows with the H6 rules: {dec.metrics?.players} players
                ({dec.metrics?.players_in_both_windows} in both), {fmt(dec.metrics?.test_decisions ?? null, 0)} test decisions.
              </div>
              <div className="ps" style={{ marginTop: 4 }}>
                Reading: the gain comes from the player's earlier hands, not the cards of the current hand. Switching adds a real
                but smaller part ({typeof dec.metrics?.switching_minus_fixed === "number" ? signed(dec.metrics.switching_minus_fixed, 4) : "–"}); {pct(dec.metrics?.share_fixed_type ?? null, 0)} of
                the gain remains with one fixed state per player, so most of it is a better estimate of how each player plays
                across situations, not a state that comes and goes. That overturned my post-hoc reading of the table below.
              </div>
            </div>
          )}
          {d.records["REP-FIXED-200NL"] && (
            <div style={{ margin: "10px 0 4px", padding: "8px 10px", border: "1px solid var(--rule)", borderRadius: 8 }}>
              <div className="ps" style={{ fontFamily: "var(--mono)", marginBottom: 4 }}>Pre-registered test on a third stake ($1/$2, 1-18 July)</div>
              <div className="tags" style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {["H10", "H11", "H12", "H13"].map((h) => <span key={h}><span className="badge">{h}</span> <Verdict v={d.records["REP-FIXED-200NL"]?.metrics?.[h]} /></span>)}
              </div>
              <div className="ps" style={{ marginTop: 4 }}>The hybrid on a third stake, and the fixed type with its own tilt: details in the panel below the
                exploratory analysis.</div>
            </div>
          )}
        </Panel>
        )}
      </div>
      {decomp.length > 0 && (
        <div style={{ marginTop: 14 }}>
          <Panel title="Where the hybrid's gain comes from" sub={<span>The same hybrid with the state belief restricted. Difference from the static model
            in nats per decision, 95% cluster-bootstrap interval; negative is better. The first two columns (test days 5-6 July) were computed
            after the H6 result was known{hasJul ? "; the third is their pre-registered re-test on later hands of the second stake (H8, H9)" : ""}.</span>}>
            <Table rows={decomp} cols={[{ key: "variant", label: "the state belief uses", render: (r) => VARIANT_LABEL[r.variant] ?? r.variant },
              { key: "nl25_diff", label: "$0.10/$0.25, 5-6 July", num: true, render: (r) => withCi(r.nl25_diff, r.nl25_ci) },
              { key: "nl50_diff", label: "$0.25/$0.50, 5-6 July", num: true, render: (r) => withCi(r.nl50_diff, r.nl50_ci) },
              ...(hasJul ? [{ key: "jul_diff", label: "$0.25/$0.50, 7-18 July", num: true, render: (r: Row) => withCi(r.jul_diff, r.jul_ci) },
                { key: "jul_share", label: "share of the gain kept, 7-18 July", num: true, render: (r: Row) => withShare(r.jul_share, r.jul_share_ci) }] : [])]} />
            {(d.decomposition_windows ?? []).length > 0 && (
              <TableView rows={d.decomposition_windows ?? []} label="Each window on its own, and one long 7-20 July window (secondary)" cols={[
                { key: "window", label: "window" },
                { key: "variant", label: "the state belief uses", render: (r) => VARIANT_LABEL[r.variant] ?? r.variant },
                { key: "mean_diff", label: "minus static", num: true, render: (r) => withCi(r.mean_diff, r.ci95) },
                { key: "share_of_gain", label: "share of the gain kept", num: true, render: (r) => withShare(r.share_of_gain, r.share_ci95) },
                { key: "players", label: "players", num: true, digits: 0 }]} />
            )}
          </Panel>
        </div>
      )}
      <FixedSharePanel d={d} />
      <FixedTypePanel d={d} />

      <h3>The hidden states the HMM found in real players</h3>
      <div className="grid g2">
        <Panel title={`States of the selected model (${tl?.model ?? ""})`} sub="Family-level frequencies of each state and how long it lasts once entered. Labels are relative to the pool and describe behaviour, not people.">
          <Table rows={profs} cols={[{ key: "state", label: "#", num: true, digits: 0 }, { key: "label", label: "label" },
            { key: "open_or_limp", label: "plays first in", num: true, render: (r) => pct(r.open_or_limp) },
            { key: "raise_first_in", label: "raises first in", num: true, render: (r) => pct(r.raise_first_in) },
            { key: "bet_when_checked_to", label: "bets when checked to", num: true, render: (r) => pct(r.bet_when_checked_to) },
            { key: "fold_vs_bet", label: "folds to a bet", num: true, render: (r) => pct(r.fold_vs_bet) },
            { key: "bluff_share", label: "weak share of bets", num: true, render: (r) => pct(r.bluff_share) },
            { key: "expected_duration_hands", label: "lasts (hands)", num: true, digits: 0 },
            { key: "stationary_share", label: "time share", num: true, render: (r) => pct(r.stationary_share) }]} />
        </Panel>
        <Panel title="Hidden-state timeline of one real player" sub="Filtered state probabilities after each test-period hand (anonymised HandHQ id).">
          {tl ? (<>
            <Select label="Player" value={String(player)} options={tl.timelines.map((x, i): [string, string] => [String(i), `${x.player.slice(0, 10)}… (${x.hands} hands)`])} onChange={(v) => setPlayer(Number(v))} />
            {line && <Plot height={240} deps={[player]} data={(c) => profs.map((p, k) => ({
              type: "scatter", mode: "lines", stackgroup: "one", name: `${k}: ${p.label}`, x: line.post.map((_, i) => i + 1), y: line.post.map((r) => r[k]),
              line: { width: 0.5, color: c.series[k % 8] }, fillcolor: c.series[k % 8], hovertemplate: `${k}: %{y:.2f}<extra></extra>`,
            }))} layout={() => ({ yaxis: { range: [0, 1], title: { text: "P(state)" } }, xaxis: { title: { text: "test-period hand" } }, hovermode: "x unified", showlegend: false })} />}
            <Legend items={profs.map((p, k) => [`${k}: ${p.label}`, `var(--s${(k % 8) + 1})`] as [string, string])} />
          </>) : <p className="ps">No timelines exported.</p>}
        </Panel>
      </div>

      {d.player_profiles && d.player_profiles.length > 0 && tl && (
        <ProfileCard d={d} player={tl.timelines[player]?.player} />
      )}

      <h3>RQ1 · how many hands until a statistic means something?</h3>
      <div className="grid g2">
        <Panel title="Stabilisation points" sub="n* = a + b of the Beta prior fitted to all training players by maximum marginal likelihood: after n* opportunities a player's own frequency gets half the weight.">
          <Table rows={d.stabilisation} cols={[{ key: "statistic", label: "statistic", render: (r) => STAT_LABEL[r.statistic] ?? r.statistic },
            { key: "prior_mean", label: "pool mean", num: true, render: (r) => pct(r.prior_mean) }, { key: "n_star", label: "n*", num: true, digits: 1 },
            { key: "train_players", label: "players", num: true, digits: 0 }]} onRow={(r) => setStat(r.statistic)} selected={d.stabilisation.findIndex((r) => r.statistic === stat)} />
          <p className="note">Click a row to see its reliability curve. {d.records["RQ1-REAL"]?.headline}</p>
        </Panel>
        <Panel title={`Split-half reliability: ${STAT_LABEL[stat] ?? stat}`} sub="Correlation between two disjoint samples of n opportunities per test-period player, against the prediction n / (n + n*).">
          <Plot height={260} deps={[stat]} data={(c) => {
            const ns: number[] = [];
            for (let n = 1; n <= 400; n *= 1.15) ns.push(n);
            return [
              { type: "scatter", mode: "lines", name: "predicted n/(n+n*)", x: ns, y: ns.map((n) => n / (n + (st?.n_star ?? 1))), line: { color: c.muted, dash: "dot", width: 2 } },
              { type: "scatter", mode: "markers", name: "observed", x: curves.map((r) => r.n), y: curves.map((r) => r.observed), marker: { color: c.series[0], size: 9 },
                text: curves.map((r) => `${r.players} players`), hovertemplate: "n=%{x}: r=%{y:.3f} (%{text})<extra></extra>" },
            ];
          }} layout={() => ({ xaxis: { type: "log", title: { text: "opportunities per player (n)" } }, yaxis: { range: [0, 1], title: { text: "reliability" } } })} />
        </Panel>
      </div>

      {plu && (<>
        <h3>What showdowns hide: bluff shares with every card known (Pluribus hands)</h3>
        <div className="grid g2">
          <Panel title="Weak-hand share of postflop bets and raises" sub="True share (all hole cards known) with 95% bootstrap interval, against the share among bets that reached showdown, which is all a HUD sees.">
            <Plot height={320} deps={[plu]} data={(c) => {
              const rows = plu.players.slice().sort((a, b) => a.true_bluff_share - b.true_bluff_share);
              return [
                { type: "scatter", mode: "markers", name: "true (all cards)", y: rows.map((r) => r.player), x: rows.map((r) => r.true_bluff_share),
                  error_x: { type: "data", symmetric: false, array: rows.map((r) => r.true_bluff_ci_hi - r.true_bluff_share), arrayminus: rows.map((r) => r.true_bluff_share - r.true_bluff_ci_lo), color: c.series[0], thickness: 1 },
                  marker: { color: c.series[0], size: 9 } },
                { type: "scatter", mode: "markers", name: "showdowns only", y: rows.map((r) => r.player), x: rows.map((r) => r.showdown_bluff_share), marker: { color: c.series[1], size: 9, symbol: "diamond" } },
              ];
            }} layout={() => ({ xaxis: { title: { text: "share of bets made with weak hands" }, tickformat: ".0%" }, margin: { l: 90, r: 14, t: 6, b: 40 } })} />
            <Legend items={[["true (all cards)", "var(--s1)"], ["showdowns only", "var(--s2)"]]} />
          </Panel>
          <Panel title="By street" sub={plu.record?.headline}>
            <Table rows={plu.by_street} cols={[{ key: "street", label: "street", render: (r) => ["preflop", "flop", "turn", "river"][r.street] },
              { key: "aggressive_actions", label: "bets+raises", num: true, digits: 0 }, { key: "shown", label: "shown", num: true, digits: 0 },
              { key: "true_bluff_share", label: "weak, true", num: true, render: (r) => pct(r.true_bluff_share) },
              { key: "showdown_bluff_share", label: "weak, shown", num: true, render: (r) => pct(r.showdown_bluff_share) },
              { key: "true_value_share", label: "strong, true", num: true, render: (r) => pct(r.true_value_share) },
              { key: "showdown_value_share", label: "strong, shown", num: true, render: (r) => pct(r.showdown_value_share) }]} />
            <TableView rows={plu.players} cols={[{ key: "player", label: "player" }, { key: "aggressive_actions", label: "bets+raises", num: true, digits: 0 },
              { key: "true_bluff_share", label: "weak, true", num: true, render: (r) => pct(r.true_bluff_share) },
              { key: "eb_bluff_share", label: "weak, shrunk (EB)", num: true, render: (r) => pct(r.eb_bluff_share) },
              { key: "showdown_bluff_share", label: "weak, shown", num: true, render: (r) => pct(r.showdown_bluff_share) },
              { key: "share_of_bets_shown", label: "bets shown", num: true, render: (r) => pct(r.share_of_bets_shown) }]} label="Per-player table" />
          </Panel>
        </div>
      </>)}
    </div>
  );
}
