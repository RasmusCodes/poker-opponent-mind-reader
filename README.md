# Poker Opponent Mind Reader

Bayesian and hidden-Markov opponent modelling for poker: infer hidden, changing opponent tendencies from the actions
they take in each situation, measure how much that helps predict their next action on real hand histories, and test
whether exploiting the inferred tendencies earns more than a baseline strategy against simulated opponents.

> **Status:** engine, importers, simulator and tests are in place; the analysis plan is fixed in
> [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), committed before any real-data test scoring. Results, tutorials
> and the interactive terminal follow in later commits.

## What is here

| Path | What it is |
|---|---|
| `src/mindreader/bayes` | Beta-Binomial and Dirichlet-Multinomial models, special functions written out (digamma, incomplete beta, Beta quantile), empirical-Bayes priors (Minka fixed point), hierarchical smoothing over a tree of situations |
| `src/mindreader/hmm` | Forward/backward (scaled and log-space), Viterbi, Baum-Welch, a batched forward-backward, and the contextual HMM whose emissions depend on the situation |
| `src/mindreader/poker` | Cards, a vectorised NumPy evaluator (5-7 cards, Omaha), situation encoding, a replay engine, importers for PHH, PokerStars text and `pe-hh/1` JSON |
| `src/mindreader/sim` | Eight behavioural states, latent-state opponents (Markov switching, tilt, adaptation), a heads-up table with real cards |
| `src/mindreader/models` | Predictive opponent models scored decision by decision |
| `src/mindreader/decision` | Baseline and exploitative decision rules, an analytic river game |

## Quick start

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
pytest -m "not slow"
```

MIT licence.
