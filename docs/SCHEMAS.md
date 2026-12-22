# Output schemas

## Experiment record (`results/<ID>/result.json`, schema `mindreader-results/1`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `mindreader-results/1` |
| `experiment_id` | string | e.g. `RQ2-REAL`; stable across re-runs |
| `title`, `research_question` | string | what is asked; RQ1-RQ5 |
| `data_kind` | string | `synthetic`, `historical`, `historical-oos` (fitted on earlier, scored on later real data) or `analytic` |
| `created` | string | UTC ISO-8601 timestamp of the run |
| `package_version`, `model_version` | string | `mindreader` version and estimator version (`mindreader-models/1.0`) |
| `git_commit` | string | short commit of the code that produced the record |
| `seeds` | list / object | every random seed used |
| `config` | object | cohorts, grids, selections, hyper-parameters, `pre_registered: false` for exploratory work |
| `data_provenance` | object | dataset, upstream URL and commit, licence, filter, counts, build time |
| `metrics` | object | flat numbers (log-loss, differences, p-values, counts, ...) |
| `tables` | object | table name → CSV file in the same folder |
| `headline` | string | one sentence generated from the numbers |
| `verdict` | string or null | for pre-registered hypotheses: `supported`, `not supported`, `opposite direction`; `exploratory` otherwise |

Tables are plain CSV with a header row; list-valued cells (e.g. `ci95`) are JSON arrays.

## Index files

* `results/index.json`: one header per experiment (`experiment_id, title, research_question, data_kind, created,
  headline, verdict, git_commit`).
* `results/terminal_experiments.json`: the quant terminal's SDK format (see that repository's `sdk/terminal_sdk.py`):
  `name, metrics, logged, result_kind, hypothesis, dataset, costs, oos, verdict`. Poker opponent modelling has no
  trading costs; `costs` says so explicitly.
* `quant-terminal.yaml` and `project.json` at the repository root describe the project for discovery.

## Decision table (`data/processed/<source>/decisions-*.parquet`, not committed)

| Column | Type | Meaning |
|---|---|---|
| `hand_key` | int64 | hand id (HandHQ: site hand number, chronological) |
| `t` | int32 | seconds since 2009-07-01 00:00 ET |
| `table`, `n_players`, `player`, `seat`, `order` | | table id, players dealt, anonymised id, seat index (SB = 0), decision number in the hand |
| `street`, `family`, `action` | int8 | 0-3; decision family 0-4; action 0-5 (fold, check, call, bet small, bet large, raise) |
| `path` | string | situation path `FAMILY|street|pressure|position/players|texture/depth` |
| `to_call`, `pot`, `amount`, `stack` | float32 | big blinds |
| `legal` | int8 | bit mask of legal actions |
| `hole_known`, `pct`, `bucket`, `showdown` | | cards known; made-hand percentile; strength bucket (0 weak, 1 medium, 2 strong, −1 unknown); reached showdown |
| `net` | float32 | player's net result for the hand in big blinds (reconstructed; NaN when not settleable) |

## Web data (`web/public/data/*.json`)

`meta.json` (experiment records + provenance), `lab.json` (context tree, true per-state tables, trained HMM, per-state
hand libraries), `real.json`, `synthetic.json`, `strategy.json`, `pluribus.json`, `replay.json`, and
`results/<ID>/` copies for downloads. Every file carries `generated`, `package_version`, `model_version`, `git_commit`.

## Hand interchange

Importers read PHH (`.phh`/`.phhs`), PokerStars text and the sibling project's `pe-hh/1` JSON; `hand_to_pehh` writes
`pe-hh/1` so simulated hands from here can be analysed with poker-ecosystem.
