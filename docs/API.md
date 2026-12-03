# APIs

## Python

```python
from mindreader.bayes import Beta, Dirichlet, EmpiricalBayesBeta, smooth_tree, PlayerContextModel
from mindreader.hmm import posteriors, viterbi, CategoricalHMM
from mindreader.hmm.contextual import ContextualHMM
from mindreader.poker.importers import load_any          # PHH, PokerStars text, pe-hh/1
from mindreader.poker.replay import replay               # HandRecord -> decisions with situations
from mindreader.models import DecisionSet, StaticModel, HMMModel, PopulationModel, summarise
from mindreader.sim import make_opponent, OpponentAgent, play_match, PROFILES
from mindreader.decision import BaselineAgent, ExploitAgent, StaticPredictor, HMMPredictor, bayes_call, evpi
```

Typical flow: `hands = load_any("session.txt")` → `decisions = [d for h in hands for d in replay(h).decisions]` →
build a `DecisionSet` (`DecisionSet.from_frame` on a DataFrame with `player, hand_key, order, path, action, family,
legal, bucket`) → `StaticModel().fit(train).predict_all(ds)` or `ContextualHMM(K, ds.tree).fit(train)` then
`.filter(ds)` for causal predictions and state beliefs.

## Command line

```sh
mindreader analyze session.txt --player alice        # profiles with posterior means and 90% intervals; state timeline
mindreader simulate --profile tilter --hands 500 --out hands.jsonl [--pehh]
mindreader experiments
mindreader reproduce [--only synthetic real]
mindreader serve --port 8893                          # API + the web terminal
```

## HTTP (optional, `pip install -e ".[api]"`)

| Method | Path | Body / response |
|---|---|---|
| GET | `/api/health` | `{status, version, model_version, experiments, actions, families}` |
| GET | `/api/experiments` | `results/index.json` |
| GET | `/api/experiments/{id}` | one experiment record (schema in SCHEMAS.md) |
| POST | `/api/analyze` | `{text, format: "auto" | "phh" | "pokerstars" | "pe-hh", player?}` → `{hands, decisions, profiles: [{player, decisions, hands, tendencies: {name: {opportunities, yes, raw, posterior_mean, ci90, prior}}}], timeline?}` |

Tendency priors come from the HandHQ training-period fit (RQ1-REAL stabilisation table: prior mean and strength n*);
the optional timeline uses the selected real-data HMM (`results/RQ2-REAL/hmm_model.json`). The service runs locally;
uploaded text is processed in memory and not stored.
