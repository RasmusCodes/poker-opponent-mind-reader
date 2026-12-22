# Architecture

```
hand histories (PHH, PokerStars text, pe-hh/1 JSON)          synthetic opponents (sim/)
        │ importers → HandRecord (PHH-like events, amounts in bb)       │ heads-up table → HandRecord + truth
        └───────────────────────────► poker/replay.py ◄──────────────────┘
                                       one Decision per voluntary action, with its situation path
                                       (family | street | pressure | position×players | texture×depth),
                                       legal actions, strength at showdown, net result
                                              │
                      datasets/phh_build.py   ▼   models/dataset.py
                      (Parquet, DuckDB)   DecisionSet: arrays ordered by player → hand → decision,
                                          a ContextTree of situations, steps (= hands) and sequences (= players)
                                              │
        ┌──────────────────────┬──────────────┴──────────────┬───────────────────────────┐
  bayes/ (Beta, Dirichlet,   models/predictive.py          hmm/contextual.py            decision/
  empirical Bayes, tree      population, frequency,        hand-level hidden states,    baseline + exploit agents
  smoothing, per-player      static, forgetting,           situation-conditioned        fed by Population / Static /
  model)                     logistic                      emissions, MAP-EM, filter    HMM / Oracle predictors
        └──────────────────────┴──────────────┬──────────────┴───────────────────────────┘
                                              ▼
                         experiments/ (pre-registered + synthetic + exploratory + replication + decomposition test)
                         registry.write_result → results/<ID>/result.json + CSV, index.json, terminal_experiments.json
                                              │
                         export/web.py → web/public/data/*.json → web/ (React + TypeScript, engine port)
                         api/server.py (FastAPI, optional) · cli.py
```

## Design decisions

* **One situation encoding for everything.** Real hands, simulated hands and the exploit agent's look-ahead all go
  through `poker/replay.py`, so a context means the same thing in every study. The simulator re-replays its own hands
  and fails loudly if the replay disagrees with what it logged.
* **Hands are the time steps of the HMM.** A player's state is held within a hand; a hand's emission is a product over
  its decisions. Training uses a batched forward-backward over players.
* **Everything causal at evaluation time.** Parameters come from the training period; every model then predicts each
  decision from earlier decisions only, updating online, exactly as a player at the table could.
* **Results are records.** Every study writes the same schema (docs/SCHEMAS.md) with its git commit, seeds, config and
  data provenance; the web terminal reads only these exports.
* **The browser runs the same algorithms.** The TypeScript engine (`web/src/engine`) re-implements the special
  functions, HMM algorithms, contextual filter, static model and river game; `web/tests/parity.test.ts` checks it against
  values exported from Python (17 checks, agreement to 1e-8 or better).
* **No Node required.** `scripts/build_web.py` runs the official TypeScript compiler inside embedded V8 (mini-racer),
  type-checks with `strict`, transpiles, and bundles with a 40-line CommonJS loader; vendor packages are fetched from the
  npm registry and checked against `web/vendor.lock.json` (sha512). With Node, `web/package.json` does the same type check.

## Packages

| Package | Responsibility |
|---|---|
| `bayes` | special functions, Beta-Binomial, Dirichlet-Multinomial, Minka fixed point, empirical Bayes, context tree, per-player model |
| `hmm` | forward/backward/Viterbi (scaled, log, batched), categorical Baum-Welch, contextual HMM |
| `poker` | cards, NumPy evaluator (incl. Omaha), context vocabulary, hand/decision records, replay, importers, variants |
| `sim` | archetypes and policy, latent-state opponents, heads-up table, per-state hand libraries |
| `models` | DecisionSet, predictive models, scoring rules and cluster bootstrap |
| `decision` | baseline and exploit agents, predictors, river game |
| `datasets` | PHH → Parquet build, HandHQ loader with DuckDB |
| `experiments` | studies and the results registry |
| `export`, `api`, `cli` | web data export, local API, command line |
