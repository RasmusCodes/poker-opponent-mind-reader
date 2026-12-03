# Limitations

**Data**
* Real data are one site, one stake ($0.10/$0.25), six days of July 2009, 6-max only. Player pools, stakes and eras
  differ; nothing here says how 2026 players behave.
* Hole cards are known only at showdown in HandHQ: strength-based quantities (bluff and value shares) use a selected
  sample. The Pluribus study shows the direction of the bias (shown bets understate bluffing).
* The per-hand net result is reconstructed (the source field is unreliable); rake and side pots are ignored. Only the
  exploratory tilt study uses it.
* Hand strength is a made-hand percentile on the current board: draws count as weak, so "bluff" includes semi-bluffs.

**Models**
* Decisions within a hand are treated as conditionally independent given the state; they share hidden cards. This
  inflates the number of states preferred by held-out likelihood and lets hand-level states absorb card strength.
* Situation trees are fixed by hand (five levels); smoothing uses plug-in parent estimates (empirical Bayes), so
  intervals are slightly too narrow where parents are poorly estimated.
* The HMM's states are shared across players; per-player emission tables inside an HMM were explored only as the
  hybrid (exploratory, needs replication).
* First-order Markov dynamics with geometric durations; no explicit tilt triggers in the real-data models.

**Decision engine and simulation**
* The exploit rule is a one-step expected-value heuristic with a two-size bet menu, not an equilibrium or a full
  best response; better beliefs cannot fix its blind spots (the true-state oracle was not uniformly best).
* Simulated opponents are a few clean archetypes; real opponents are noisier and continuous, so simulated win rates are
  an optimistic bound for this rule, not a forecast.
* No rake in the simulator; heads-up only.

**Process**
* A 40-player pipeline smoke test printed test-period scores before the full pre-registered run (the plan was not
  changed afterwards). The exploratory hybrid and tilt analyses were designed after the pre-registered results were
  known and are labelled as such.
* PLO is supported by the importers, evaluator and context model, but the studies and the simulator use hold'em only.
