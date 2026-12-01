import React from "react";
import { Meta, load } from "./data";
import { Loading, useData } from "./components/ui";
import { Overview } from "./views/overview";
import { Lab } from "./views/lab";
import { RealData } from "./views/real";
import { Replay } from "./views/replay";
import { Strategy } from "./views/strategy";
import { MathLab } from "./views/mathlab";
import { Experiments } from "./views/experiments";

const TABS: [string, string][] = [
  ["overview", "Overview"], ["lab", "Opponent lab"], ["real", "Real players"], ["replay", "Hand replay"],
  ["strategy", "Strategy"], ["math", "Mathematics"], ["experiments", "Experiments"],
];

function useHashTab(): [string, (t: string) => void] {
  const read = () => {
    const h = location.hash.replace("#", "");
    return TABS.some(([k]) => k === h) ? h : "overview";
  };
  const [tab, setTab] = React.useState(read);
  React.useEffect(() => {
    const on = () => setTab(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return [tab, (t: string) => { location.hash = t; setTab(t); }];
}

export function App() {
  const [tab, setTab] = useHashTab();
  const { data: meta, error } = useData<Meta>(() => load<Meta>("meta.json"));
  return (
    <div className="shell">
      <header className="top">
        <div className="brand">OPPONENT MIND READER <span>· Bayesian and hidden-Markov opponent modelling</span></div>
        <div className="meta">{meta ? `v${meta.version} · ${meta.model_version} · data ${meta.generated.slice(0, 10)}` : ""}</div>
      </header>
      <nav className="tabs" role="tablist">
        {TABS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{label}</button>
        ))}
      </nav>
      {!meta ? <Loading error={error} /> : (
        <main>
          {tab === "overview" && <Overview meta={meta} go={setTab} />}
          {tab === "lab" && <Lab />}
          {tab === "real" && <RealData />}
          {tab === "replay" && <Replay />}
          {tab === "strategy" && <Strategy />}
          {tab === "math" && <MathLab />}
          {tab === "experiments" && <Experiments meta={meta} />}
        </main>
      )}
      <footer className="foot">
        Code, tutorials and every result file: <a href="https://github.com/RasmusCodes/poker-opponent-mind-reader" target="_blank" rel="noreferrer">github.com/RasmusCodes/poker-opponent-mind-reader</a>.
        Real hands: PHH dataset (University of Toronto Computer Poker Research Group, MIT licence). This is poker research, not an investment signal.
      </footer>
    </div>
  );
}
