# Poker Opponent Mind Reader

Bayesian and hidden-Markov opponent modelling for poker. Every opponent action is recorded together with its situation;
Beta/Dirichlet posteriors, hierarchical priors and hidden Markov models infer what the opponent tends to do and whether
that changes over time; the models are tested on 1.79 million real hands with a pre-registered chronological split,
the one exploratory gain is re-tested on a second, untouched stake under its own pre-registration (its explanation on
that stake's later weeks under a third, and what a follow-up suggested on a third untouched stake under a fourth), and
the models' value is measured by exploiting simulated opponents whose hidden states are known.

**[Open the research terminal](https://rasmuscodes.github.io/apps/poker-mind-reader/)** · [Project page](https://rasmuscodes.github.io/projects/poker-mind-reader/) ·
[Tutorials](tutorials/README.md) · [Findings](docs/RESEARCH.md) · [Pre-registration](docs/PREREGISTRATION.md) ·
[Replication pre-registration](docs/PREREGISTRATION_HYBRID.md) ·
[Decomposition pre-registration](docs/PREREGISTRATION_DECOMPOSITION.md) ·
[Fixed-type pre-registration](docs/PREREGISTRATION_FIXED_TYPE.md)

## What the data said

| Question | Answer | Evidence |
|---|---|---|
| RQ1 How many observations identify a tendency? | The pool's empirical-Bayes prior strength n* = a + b predicts split-half reliability n/(n + n*): within ±0.10 in 92% of cells. n* ranges from 9.5 opportunities (VPIP) to 47 (3-bet). With known style tables, a simulated opponent's style is identified with 95% probability after a median of 39 hands. | RQ1-REAL (pre-registered H1: supported), RQ1-SYN |
| RQ2 When does an HMM beat static statistics? | In simulation, in all 18 cells tested, largely because simulated opponents are a few discrete styles. On real players it did **not**: per-player hierarchical statistics beat the shared-state HMM by 0.011 nats per decision on the test days. What did help is letting shared states *tilt each player's own statistics*: found exploratorily at $0.10/$0.25 (0.003 better than static), then confirmed by a pre-registered test on an untouched stake, $0.25/$0.50 (0.0085 better, 95% CI 0.0055 to 0.0116, on 33 players, the only ones with enough hands), again on that stake's later weeks (0.0082, 75 players), and on a third untouched stake, $1/$2 (0.0048, CI 0.0040 to 0.0056, 225 players). Nearly all of the gain comes from the player's earlier hands (93-94%), and most of it remains with one fixed state per player: it is mostly a better estimate of each player's tendencies, not a state that comes and goes. An exploratory follow-up traced why one fixed state had kept as little as 18% to a tilt chosen for the switching model and to long player histories; both readings then held on $1/$2 under their own plan: with its own tilt (ρ = 0.25, fixed in advance) one fixed state keeps 84% of the gain (79% to 90%), and the players with the longest histories gain least from the pooling. | RQ2-REAL (H2: opposite direction), RQ2-SYN, EXP-HYBRID, REP-HYBRID-50NL (H6: supported), REP-DECOMP-50NL (H7, H8: supported; H9: not supported), EXP-FIXED-SHARE, REP-FIXED-200NL (H10-H13: supported) |
| RQ3 How fast should a model adapt? | In simulation the best memory tracks the regime length (λ from 0.80 to 0.995) and the HMM beats any fixed memory. On real players over six days any forgetting hurt (best λ = 0.998 still lost 0.014 nats). | RQ3-REAL (H3: opposite direction), RQ3-SYN |
| RQ4 How to avoid over-fitting small samples? | Shrink to the pool: for new players hierarchical estimates beat raw HUD frequencies by 0.042 nats and finest-situation frequencies by 0.090. Choose model size on held-out data: training likelihood rewards every extra state. | RQ4-REAL (H4: supported), RQ4-SYN, PLU-SHOWDOWN |
| RQ5 Does exploitation earn more in simulation? | Usually, but less reliably than hoped: the static and HMM exploiters each beat the baseline with 95% confidence against 5 of 11 opponent profiles (pre-registered bar: most), and the HMM exploiter never beat the static one. | RQ5-SYN (H5a, H5b: not supported) |

Every number comes from a record in [`results/`](results) (JSON + CSV with timestamps, git commit, seeds, config and data
provenance). Failed hypotheses and the deviations from the pre-registration are listed in [docs/RESEARCH.md](docs/RESEARCH.md).

## What is in the repository

| Path | What it is |
|---|---|
| `src/mindreader/bayes` | Beta-Binomial and Dirichlet-Multinomial models; digamma, incomplete beta and Beta quantile written out; Minka's fixed point; empirical Bayes; smoothing over a tree of situations; the per-player model with forgetting |
| `src/mindreader/hmm` | forward/backward (scaled, log-space, batched), Viterbi, Baum-Welch, and the contextual HMM: hand-level hidden states with situation-conditioned emissions and showdown evidence |
| `src/mindreader/poker` | cards, a vectorised NumPy evaluator (5-7 cards, Omaha), the situation encoding, a replay engine that rebuilds pots and contexts, importers for PHH, PokerStars text and poker-ecosystem's `pe-hh/1` |
| `src/mindreader/sim` | eight behavioural states, latent-state opponents (Markov switching, tilt, adaptation), a heads-up table with real cards, per-state hand libraries |
| `src/mindreader/models`, `decision` | predictive models scored decision by decision; baseline and exploit agents; the river bluff-catcher game |
| `src/mindreader/experiments` | the studies; `registry.py` writes the result records |
| `tutorials/` | nine derivation-first tutorials with figures of intermediate calculations |
| `web/` | the React + TypeScript research terminal and its TypeScript engine port, checked against Python by 17 parity tests |
| `docs/` | [pre-registration](docs/PREREGISTRATION.md), [replication pre-registration](docs/PREREGISTRATION_HYBRID.md), [decomposition pre-registration](docs/PREREGISTRATION_DECOMPOSITION.md), [fixed-type pre-registration](docs/PREREGISTRATION_FIXED_TYPE.md), [findings](docs/RESEARCH.md), [data](docs/DATA.md), [architecture](docs/ARCHITECTURE.md), [APIs](docs/API.md), [schemas](docs/SCHEMAS.md), [limitations](docs/LIMITATIONS.md) |

## Quick start

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-full.txt && .venv/bin/pip install --no-deps -e .
pytest -m "not slow"                          # 76 tests (one more, all 2.6M five-card hands, with -m slow)
mindreader simulate --profile tilter --hands 500 --out hands.jsonl
mindreader analyze path/to/hands.txt --player someone
python scripts/build_web.py --test            # type-check + parity tests + build web/dist (no Node needed)
mindreader serve                              # local API and terminal at http://127.0.0.1:8893
```

Reproducing the studies needs the real data (see [docs/DATA.md](docs/DATA.md)), then `python scripts/reproduce.py`
(about three hours on a laptop; every step is seeded). A full re-run reproduced every pre-registered score, selection and
verdict; the two sources of run-to-run variation it exposed (database row order before a seeded draw, process
completion order) are fixed, as described in [docs/RESEARCH.md](docs/RESEARCH.md#reproducibility).

## How it relates to my other poker work

[poker-ecosystem](https://github.com/RasmusCodes/poker-ecosystem) has exact evaluators, CFR solvers and a static
hierarchical Beta-Binomial opponent model validated on stationary bots. This project asks what that kind of model
misses: situations (a raise is not a raise), change over time (hidden states, forgetting), real players rather than
bots, and what the difference is worth. It reads and writes poker-ecosystem's `pe-hh/1` hand format.

## Data and licences

Real hands: [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset) (MIT): HandHQ anonymised PokerStars
hands and the Pluribus hands. Raw data are not redistributed here; the replay sample in `web/public/data/replay.json`
includes 40 Pluribus hands. Code: MIT, see [LICENSE](LICENSE). This is poker research, not an investment signal.
