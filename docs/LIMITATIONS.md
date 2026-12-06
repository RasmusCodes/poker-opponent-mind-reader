# Limitations

**Data**
* Real data are one site in July 2009, 6-max only: the main study uses six days of $0.10/$0.25; the hybrid's
  pre-registered tests use $0.25/$0.50, where few players have enough hands (33 for H6 on 1-6 July, 75 for H7-H9 on
  7-18 July), and $1/$2 (225 for H10-H13 on 1-18 July). Player pools, stakes and eras differ; nothing here says how 2026
  players behave.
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
  hybrid, which then replicated on a second stake (H6, H7). Most of its gain does not need the state to change (H9):
  it comes from the states pooling a player's behaviour across situations. How much pooling adds depends on how long
  each player's history is and on a tilt chosen for the switching model (exploratory in EXP-FIXED-SHARE, confirmed on
  $1/$2 by H10-H13; the history result is an association across players, not a tested mechanism). Its states are statistical, not
  psychological: the part that does change over hands can track the table (who the opponents are, how the game is
  running) as much as the player's mood, and nothing in the data separates the two.
* First-order Markov dynamics with geometric durations; no explicit tilt triggers in the real-data models.

**Decision engine and simulation**
* The exploit rule is a one-step expected-value heuristic with a two-size bet menu, not an equilibrium or a full
  best response; better beliefs cannot fix its blind spots (the true-state oracle was not uniformly best).
* Simulated opponents are a few clean archetypes; real opponents are noisier and continuous, so simulated win rates are
  an optimistic bound for this rule, not a forecast.
* No rake in the simulator; heads-up only.

**Process**
* A 40-player pipeline smoke test printed test-period scores before the full pre-registered run (the plan was not
  changed afterwards). The exploratory hybrid, tilt and fixed-share analyses were designed after the pre-registered
  results were known and are labelled as such.
* The H6 analysis script was written after the replication data had been built (only counts of hands, players and
  decisions had been seen) and before any model touched them; the per-player and decomposition checks were added after
  the H6 result was known. The script as first run is commit `151a1c1`, and the re-run with the checks gave identical
  primary numbers.
* The H7-H9 thresholds were set after the decomposition had been computed on 1-6 July (already analysed data), which
  is why that plan quotes those values; the 7-20 July hands had been counted but not modelled. The H10-H13 thresholds
  were likewise set with the exploratory values and the 7-18 July reference values in view; the $1/$2 hands had not
  been downloaded.
* PLO is supported by the importers, evaluator and context model, but the studies and the simulator use hold'em only.
