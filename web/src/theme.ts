// Colours come from CSS custom properties (light/dark steps of the validated categorical palette), read at render
// time so charts follow the host site's theme. Hue order is fixed: state i always gets slot i.
import React from "react";

export interface Colors { ink: string; ink2: string; muted: string; rule: string; grid: string; axis: string; surface: string;
  surface2: string; accent: string; series: string[]; good: string; bad: string }

export function readColors(): Colors {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string) => cs.getPropertyValue(n).trim();
  return {
    ink: v("--ink"), ink2: v("--ink-2"), muted: v("--muted"), rule: v("--rule"), grid: v("--grid"), axis: v("--axis"),
    surface: v("--surface"), surface2: v("--surface-2"), accent: v("--accent"), good: v("--good"), bad: v("--bad"),
    series: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`)),
  };
}

/** Re-render on theme changes (data-theme attribute or the OS setting). */
export function useThemeTick(): number {
  const [tick, setTick] = React.useState(0);
  React.useEffect(() => {
    const bump = () => setTick((t) => t + 1);
    const mo = new MutationObserver(bump);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", bump);
    const onStorage = (e: StorageEvent) => {
      if (e.key === "theme" && e.newValue) document.documentElement.setAttribute("data-theme", e.newValue);
    };
    window.addEventListener("storage", onStorage);
    return () => { mo.disconnect(); mq.removeEventListener("change", bump); window.removeEventListener("storage", onStorage); };
  }, []);
  return tick;
}

export const STATE_LABELS = ["Tight", "Loose", "Aggressive", "Passive", "Bluff-heavy", "Value-heavy", "Exploitative", "Unpredictable"];

export function baseLayout(c: Colors, extra: Record<string, any> = {}): Record<string, any> {
  const axis = (a: Record<string, any> = {}) => ({ gridcolor: c.grid, linecolor: c.axis, zerolinecolor: c.axis,
    tickfont: { color: c.muted, size: 11 }, title: { font: { color: c.ink2, size: 12 } }, automargin: true, ...a });
  const { xaxis, yaxis, ...rest } = extra;
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, system-ui, sans-serif", size: 12, color: c.ink2 },
    margin: { l: 52, r: 14, t: 10, b: 44 }, hovermode: "closest",
    hoverlabel: { font: { family: "IBM Plex Mono, monospace", size: 11 }, bgcolor: c.surface, bordercolor: c.rule, font_color: c.ink },
    // series identity lives in the HTML legends under each chart (they never collide with axis titles)
    showlegend: false, legend: { orientation: "h", y: -0.22, font: { size: 11, color: c.ink2 } },
    xaxis: axis(xaxis), yaxis: axis(yaxis), ...rest,
  };
}
