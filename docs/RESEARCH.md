# Findings

All numbers come from the records in `results/` (re-run end to end at commit `ab81fb0`; scores, selections and verdicts
reproduced exactly; RQ1-REAL and EXP-TILT were regenerated at `f0abc8e` after the fixes listed under
"Reproducibility", EXP-HYBRID at `0baaca8` with the same numbers plus a post-hoc decomposition, the exploratory
EXP-FIXED-SHARE at `2b33242` from parts computed at `31cd27f`; every record names the
commit that produced it and whether the code differed from it, `git_dirty`). Data kinds: **synthetic** (simulated opponents with known hidden
states), **historical-oos** (real HandHQ hands, fitted on 1-3 July, selected on 4 July, scored once on 5-6 July), and
**historical** (descriptive analysis of real hands). The plan for the real-data tests and the exploitation study was
committed before they were run: [PREREGISTRATION.md](PREREGISTRATION.md) (commit `d8cd865`). The replication of the one
exploratory gain (H6) has its own plan, committed before its data were downloaded:
[PREREGISTRATION_HYBRID.md](PREREGISTRATION_HYBRID.md) (commit `09f21fa`). So does the test of where that gain comes from
(H7-H9), committed before any model was fitted on its hands:
[PREREGISTRATION_DECOMPOSITION.md](PREREGISTRATION_DECOMPOSITION.md) (commit `088d119`). The test of what the exploratory
EXP-FIXED-SHARE suggested (H10-H13) was committed and pushed before its stake, $1/$2, was downloaded:
[PREREGISTRATION_FIXED_TYPE.md](PREREGISTRATION_FIXED_TYPE.md) (commit `4e55018`).

## Pre-registered hypotheses

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | The pool's empirical-Bayes prior strength n* predicts split-half reliability n/(n + n*) within ±0.10 in ≥ 80% of cells | 22 of 24 cells (92%) | **supported** |
| H2 | The selected HMM beats the selected static model on warm-cohort test log-loss | HMM worse by +0.0107 nats/decision (95% CI +0.0081 to +0.0135), Holm p = 0.002 | **opposite direction** |
| H3 | The selected forgetting model beats the static model | worse by +0.0141 (CI +0.0120 to +0.0163), Holm p = 0.002 | **opposite direction** |
| H4 | For new players, the static hierarchical model beats raw HUD frequencies and finest-situation frequencies | −0.0419 (CI −0.0465 to −0.0370) and −0.0902 (CI −0.0979 to −0.0827), Holm p = 0.002 each | **supported** |
| H5a | Exploit-static and exploit-HMM beat the baseline (95% CI above zero) against most of 11 simulated profiles | 5 of 11 each | **not supported** |
| H5b | Exploit-HMM beats exploit-static against switching profiles but not stationary ones | 0 of 4 switching, 0 of 7 stationary | **not supported** |
| H6 | On an untouched stake ($0.25/$0.50), the hybrid (ρ = 0.5, fixed in advance) beats the static model on warm-cohort test log-loss, by at least 0.002 nats per decision | −0.0085 (95% CI −0.0116 to −0.0055) on 26,739 decisions from 33 players | **supported** |
| H7 | On later hands of that stake (7-18 July, two windows with the H6 rules), the hybrid beats the static model again, by at least 0.002 | −0.0082 (95% CI −0.0106 to −0.0059) on 70,809 decisions from 75 players | **supported** |
| H8 | The player's earlier hands alone keep at least three quarters of the hybrid's gain (lower end of the 95% interval) | 94% (92% to 96%) | **supported** |
| H9 | Most of the gain needs the state to change: switching beats one fixed state per player, which keeps at most half of the gain | switching better by 0.0025 (CI 0.0016 to 0.0034), but the fixed state keeps 69% (54% to 81%) | **not supported** |
| H10 | On a third untouched stake ($1/$2, 1-18 July, three windows with the H6 rules), the hybrid (ρ = 0.5) beats the static model by at least 0.002 | −0.0048 (95% CI −0.0056 to −0.0040) on 475,219 decisions from 225 players | **supported** |
| H11 | With its own tilt (ρ = 0.25, fixed in advance), one fixed state per player keeps at least 75% of the hybrid's gain, with the lower end of the interval at least 50% | 84% (79% to 90%) | **supported** |
| H12 | The fixed type predicts better with ρ = 0.25 than with ρ = 0.5 | −0.0017 (CI −0.0022 to −0.0012) | **supported** |
| H13 | Players with longer histories gain less from the fixed type's pooling: the longest-history third minus the shortest is above zero | +0.0045 (CI +0.0024 to +0.0066); thirds −0.0051, −0.0031, −0.0007 | **supported** |

(Bootstrap p-values cannot resolve below 1/2,000 = 0.0005; four tests, so Holm's smallest adjusted value is 0.002. H6 is
a single test under its own plan, so no adjustment applies; its p-value is at the floor. H7-H9 make three different
claims under a third plan and get a verdict each, without adjustment; so do H10-H13 under a fourth, where H11-H13 could
be read only because H10's interval lay below zero.)

## RQ1 · How many observations are needed?

*Real data (RQ1-REAL).* Fitted prior strengths n* (opportunities until a player's own frequency gets half the weight):
VPIP 9.5, flop c-bet 10.8, fold to a 3-bet 11.1, river bet when checked to 11.7, PFR 20.9, fold to a flop bet 24.3,
raise a flop bet 33.8, 3-bet 46.6. The theoretical reliability curve n/(n + n*) (derived in tutorial 03) matched the
measured split-half reliability on test-period players.

*Synthetic (RQ1-SYN).* With each style's true tables known, the posterior put 95% on an opponent's true style after a
median of 39 hands (seven styles, uniform prior). The KL rate to the nearest alternative style orders the difficulty:
styles that differ mainly in how they play strong hands take longest. A flat-prior 90% Beta interval had frequentist
coverage between 0.88 and 0.96 at every n from 5 to 1,000 (400 simulated players per cell, so ±0.03 is noise).

## RQ2 · When does an HMM beat static statistics?

*Synthetic (RQ2-SYN).* In all 18 cells of the phase diagram (3 state separations × 6 regime lengths) the 2-state HMM beat
the per-player static model, by 0.011 to 0.053 nats per decision, with the largest gains for well-separated states and
regimes of 100-1,000 hands. It also won with no switching at all (0.030 on average), because the simulated players come
from two discrete styles that the HMM pools: identifying the style once is worth more than estimating hundreds of cells
per player.

*Real data (RQ2-REAL, H2).* The opposite. Test log-loss on 634,980 warm-cohort decisions:

| model | test log-loss | | model | test log-loss |
|---|---|---|---|---|
| population only | 0.6857 | | HMM, K = 6 (selected) | 0.6296 |
| raw HUD (family × street) | 0.6658 | | type mixture, K = 6 | 0.6324 |
| raw finest situation | 0.6519 | | forgetting, λ = 0.998 | 0.6330 |
| **static hierarchical, κ = 8** | **0.6189** | | logistic regression | 0.6209 |

With hundreds to thousands of hands per player, a player's own smoothed statistics beat a handful of shared states.
Real players form a continuum; the six learned states are broad (from "tight passive value-heavy" to "loose") and very
persistent (expected durations of 300 to 2,100 hands), so the HMM behaves almost like a type mixture. Within the shared-
state family dynamics did help: the HMM beat the no-switching mixture by 0.0029 (CI 0.0014 to 0.0043) and the best
forgetting model by 0.0035. For new players (cold cohort) the HMM and the static model were level (−0.0005, CI −0.0036
to +0.0023), and logistic regression was best (0.7323 vs 0.7466).

*Exploratory (EXP-HYBRID, not pre-registered).* Letting the HMM's states tilt each player's own statistics,
E ∝ p_static · (θ_state/θ_pool)^ρ, with ρ = 0.5 chosen on validation, improved on the static model by 0.0032 nats per
decision on the test days (95% CI 0.0025 to 0.0038). It was designed after H2's result was known, so it was a lead, not
a finding, until the pre-registered test below.

*Confirmatory replication (REP-HYBRID-50NL, H6).* The plan ([PREREGISTRATION_HYBRID.md](PREREGISTRATION_HYBRID.md))
fixed the stake, the cohort rules, the model settings (static κ = 8; HMM K = 6, sticky 50, refitted on the new stake;
ρ = 0.5) and the decision rule before the data were downloaded. PokerStars $0.25/$0.50 is a much thinner stake: 109,310
6-max hands from 6,853 players on 1-6 July, so only 33 players had 300 hands in both the training and the test days. All
33 were used, as the plan required for fewer than 300 (the main study sampled 300). Test decisions: 26,739.

| model | test log-loss | minus static (95% CI) |
|---|---|---|
| static hierarchical, κ = 8 | 0.5948 | |
| HMM alone, K = 6, refitted | 0.5962 | +0.0013 (−0.0045 to +0.0071) |
| **hybrid, ρ = 0.5 (H6)** | **0.5863** | **−0.0085 (−0.0116 to −0.0055)** |
| hybrid with the $0.10/$0.25 HMM, not refitted | 0.5866 | −0.0082 (−0.0112 to −0.0055) |

H6 is supported. The validation day picked ρ = 0.5 again (grid 0, 0.25, 0.5, 1). The states learned on the lower stake
transfer almost without loss, although only 7 of the 33 players also appear there. The HMM alone is again no better than
the static model (H2's direction, not significant with 33 players). The gain is larger than at $0.10/$0.25 (0.0085 vs
0.0032), but with 33 players the interval cannot say whether the two stakes really differ.

*Post-hoc checks (added after the H6 result was known; not part of its decision).* With so few players, is the gain
carried by a few of them? No: 26 of the 33 were predicted better by the hybrid (exact sign test p = 0.0013), and leaving
out any one player keeps the pooled difference between −0.0097 and −0.0080. Where does the information come from? The
same hybrid with the state belief restricted (difference from static, 95% CI):

| the state belief uses | $0.10/$0.25 | $0.25/$0.50 |
|---|---|---|
| earlier hands and earlier decisions of the same hand (the model tested) | −0.0032 (−0.0038 to −0.0025) | −0.0085 (−0.0116 to −0.0055) |
| earlier hands only (belief frozen during a hand) | −0.0030 (−0.0037 to −0.0024) | −0.0078 (−0.0109 to −0.0049) |
| earlier decisions of the same hand only (restarts every hand) | −0.0006 (−0.0010 to −0.0002) | −0.0060 (−0.0090 to −0.0027) |
| everything so far, but no switching (one state per player) | −0.0006 (−0.0013 to +0.0002) | −0.0036 (−0.0067 to −0.0006) |

At both stakes nearly all of the gain survived when only earlier hands informed the state (96% and 92% of it), so the
hand-level state was not just absorbing the cards of the current hand. One fixed state per player kept less (18% and
42%), which I first read as "the gain needs the belief to move": a player's long-run statistics plus a low-dimensional
deviation that lasts a while and then changes, which would also have explained why forgetting failed (H3). Both readings
were then tested on new hands under a plan of their own (below). The first held; the second did not.

*Confirmatory test of the decomposition (REP-DECOMP-50NL, H7-H9).* The plan
([PREREGISTRATION_DECOMPOSITION.md](PREREGISTRATION_DECOMPOSITION.md)) fixed the windows, cohort rules, model settings and
thresholds before any model was fitted on the $0.25/$0.50 hands of 7-20 July; its code first reproduced H6 on 1-6 July
to the last digit. Two consecutive 6-day windows with exactly the H6 rules, 7-12 and 13-18 July, gave 75 warm players
(43 and 42; 10 in both) and 70,809 test decisions:

| the state belief uses | minus static (95% CI) | share of the gain kept (95% CI) |
|---|---|---|
| earlier hands and earlier decisions of the same hand (the model tested) | −0.0082 (−0.0106 to −0.0059) | 100% |
| earlier hands only (belief frozen during a hand) | −0.0078 (−0.0101 to −0.0055) | 94% (92% to 96%) |
| earlier decisions of the same hand only (restarts every hand) | −0.0058 (−0.0075 to −0.0039) | 70% (61% to 78%) |
| everything so far, but no switching (one state per player) | −0.0057 (−0.0081 to −0.0034) | 69% (54% to 81%) |

H7 and H8 are supported; H9 is not. The hybrid's gain held again, its second pre-registered confirmation: 66 of the 75
players were predicted better, and leaving out any one player keeps the difference between −0.0090 and −0.0079. Nearly all of the gain comes
from the player's earlier hands; what the decisions already made in the current hand add is −0.0005 (−0.0006 to
−0.0004). But one fixed state per player keeps 69% of the gain. Switching does help on top of it (−0.0025, CI −0.0034
to −0.0016), yet less than half of the gain depends on it, so H9's rule failed. Each window alone, and one long 7-20 July
window (secondary: 179 players, 194,098 test decisions), show the same pattern: earlier hands keep 92-96% of the gain,
one fixed state 65-74%. The HMM alone was again no better than the static model (−0.0008, CI −0.0062 to +0.0043), and
the validation days picked ρ = 0.5 again. At this stake the gain is now 0.0085 on 1-6 July and 0.0082 on 7-18 July
(0.0090 in the overlapping long window), and the 7-18 July interval no longer overlaps the 0.0032 of $0.10/$0.25.

What this changes: most of the hybrid's gain is a better estimate of each player's fixed tendencies, with the shared
states letting what a player does in one situation inform the others, and about a third of it comes from the state
changing over time. The post-hoc reading that the gain needs a moving deviation was wrong, and the explanation of H3
built on it loses its support. What the switching part tracks, the player or the table (opponents, game flow), the data
cannot say. Why one fixed state kept only 18% at $0.10/$0.25 is explored next.

*Exploratory (EXP-FIXED-SHARE, not pre-registered).* Why did one fixed state per player keep 18% of the gain at
$0.10/$0.25 but 42% (1-6 July) and 69% (7-18 July) at $0.25/$0.50? The checks were designed on 5 December 2026, after
H7-H9 were known, and all were chosen before any was run; nothing here is a confirmatory test. Every model and cohort is
the one already tested, reproduced first (14 checks against the saved records, all passed). The share has two parts:
pooling, what one state per player shared across situations adds over static (fixed type minus static), and switching,
what a moving state adds on top (hybrid minus fixed type). Nats per decision, 95% intervals that resample players:

| players | hybrid minus static | pooling | switching | share kept by one fixed state |
|---|---|---|---|---|
| $0.10/$0.25, 5-6 July (300) | −0.0032 (−0.0038 to −0.0025) | −0.0006 (−0.0013 to +0.0002) | −0.0026 (−0.0032 to −0.0021) | 18% (−9% to 37%) |
| $0.25/$0.50, 5-6 July (33) | −0.0085 (−0.0116 to −0.0055) | −0.0036 (−0.0067 to −0.0006) | −0.0049 (−0.0069 to −0.0032) | 42% (9% to 64%) |
| $0.25/$0.50, 7-18 July (75) | −0.0082 (−0.0106 to −0.0059) | −0.0057 (−0.0081 to −0.0034) | −0.0025 (−0.0034 to −0.0016) | 69% (54% to 81%) |

Against 7-18 July the difference in share is clear, −51 points (−80 to −25), and it lies in the pooling part: at
$0.10/$0.25 pooling is smaller by 0.0051 (0.0026 to 0.0077), while the switching parts are equal (difference −0.0001,
−0.0011 to +0.0010). Against 1-6 July, with 33 players, the share difference is not clear (−24 points, −60 to +14); that
window had a larger switching part (by 0.0023, 0.0005 to 0.0044).

- *Longer histories, less pooling.* $0.10/$0.25 players had about twice as many decisions each before the test days
  (median 2,079 against 940 to 1,180). Keeping a random 40% of each $0.10/$0.25 player's hands (whole hands, test days
  included, two draws) raised the share to 69% and 71%, keeping 20% to 86% and 88%: pooling grew to −0.0045 and −0.0047,
  then −0.0088 and −0.0091, while switching shrank a little (−0.0021 and −0.0019, then −0.0015 and −0.0012). Within each
  stake, the third of players with the longest histories gained least from pooling: at $0.10/$0.25 −0.0021, −0.0012 and
  +0.0002 (median 1,027, 2,079 and 5,402 decisions before the test days), on 7-18 July −0.0101, −0.0061 and −0.0020 (700,
  1,090 and 1,815).
- *A tilt chosen for the switching model.* ρ = 0.5 was chosen on validation for the switching hybrid and reused for the
  fixed type. Chosen on validation for the fixed type itself (grid 0.25, 0.5, 1), it is 0.25 in all three settings, and
  one fixed state then keeps 78% (66% to 90%) of the switching hybrid's gain at $0.10/$0.25, 86% (74% to 104%) on 1-6 July
  and 84% (77% to 94%) on 7-18 July.
- *Not less player-like states.* The $0.10/$0.25 states are the most player-like of the four HMMs: 78% of the variation
  in smoothed state probabilities lies between players (65%, 53% and 47% for the three $0.25/$0.50 windows), and a state
  lasts a median 561 hands (98 to 216).
- *The states still matter.* With the $0.10/$0.25 states (situations matched as in the H6 transfer), one fixed state
  keeps 92% (81% to 99%) of the gain for 1-6 July players and 93% (86% to 99%) for 7-18 July players. The other way
  round, the 1-6 July states made the fixed type worse than static for $0.10/$0.25 players (+0.0033, +0.0025 to +0.0041),
  so no share is meaningful there.
- *States fitted as fixed types* (a K = 6 mixture, no switching during EM) instead of borrowed from the switching HMM: at
  $0.10/$0.25 33% (9% to 51%) at ρ 0.5 and 80% (69% to 93%) at ρ 0.25, the validation choice; at $0.25/$0.50 79% on 1-6
  July (ρ 0.5, the validation choice) and 81% on 7-18 July (ρ 0.25, the validation choice; 74% at ρ 0.5).
- *The 18% is fragile.* The $0.10/$0.25 HMM refitted from two other EM seeds gave −26% and 21%, because pooling is near
  zero there; at $0.25/$0.50 the other seeds gave 61% and 63% (1-6 July), 74% and 69% (7-18 July).

Reading: the low share at $0.10/$0.25 is a small pooling part, not a large switching part. Long histories and a tilt
chosen for the switching model both go with it, and are probably one effect: the longer a player's history, the more of
a fixed deviation their own statistics already hold, so the same tilt adds less and over-corrects more. That mechanism
was not tested directly. H9's verdict stands as pre-registered; with its own ρ the fixed type keeps even more (84% on 7-18
July), so the part that needs switching is 14% to 22% of the gain in every setting rather than a third. These are post-hoc
numbers: a fixed type with ρ set in advance would need new hands to confirm them.

*Confirmatory test of the fixed type with its own tilt (REP-FIXED-200NL, H10-H13).* The plan
([PREREGISTRATION_FIXED_TYPE.md](PREREGISTRATION_FIXED_TYPE.md)) was committed and pushed before its stake was
downloaded; its code first reproduced REP-DECOMP-50NL and EXP-FIXED-SHARE on 7-18 July (18 checks, exact). PokerStars
$1/$2, 1-18 July, in three 6-day windows with the H6 rules; the switching hybrid at ρ = 0.5 and the fixed type at
ρ = 0.25, both fixed in advance; one seed. This stake has many more regulars than $0.25/$0.50: 119, 100 and 118 players
qualified in the three windows, 225 in all (85 in more than one), with 475,219 test decisions; 9 of them also played
$0.25/$0.50 and 3 $0.10/$0.25. Nats per decision, 95% intervals that resample players:

| model on $1/$2, 1-18 July (225 players) | minus static | share of the hybrid's gain kept |
|---|---|---|
| switching hybrid, ρ 0.5 (H10) | −0.0048 (−0.0056 to −0.0040) | 100% |
| earlier hands only, ρ 0.5 | −0.0045 (−0.0053 to −0.0037) | 93% (91% to 94%) |
| this hand only, ρ 0.5 | −0.0013 (−0.0024 to +0.0003) | 28% (−7% to 47%) |
| one fixed state per player, ρ 0.5 | −0.0023 (−0.0033 to −0.0014) | 48% (33% to 60%) |
| **one fixed state per player, ρ 0.25 (H11)** | **−0.0040 (−0.0046 to −0.0035)** | **84% (79% to 90%)** |
| HMM alone | +0.0048 (+0.0017 to +0.0081) | |

All four hypotheses are supported. The hybrid beat the static model on a third stake (H10), its third pre-registered
confirmation: 192 of the 225 players were predicted better (exact sign test p = 2 × 10⁻²⁸), and leaving out any one
player keeps the difference between −0.0050 and −0.0047. With its own tilt, one fixed state per player keeps 84% of the
gain (H11), inside the exploratory 78% to 86%; with the borrowed ρ = 0.5 it keeps 48%, between the 18% of $0.10/$0.25
and the 42% to 69% of $0.25/$0.50. The lighter tilt is better for the fixed type (H12), with an interval well clear of
zero where the exploratory one had only just excluded it, and the validation days chose ρ = 0.25 for the fixed type and
0.5 for the switching hybrid once more. Pooling shrinks as history grows (H13): at ρ = 0.5 the thirds with a median 824,
1,663 and 3,738 decisions before the test days gained −0.0051, −0.0031 and −0.0007; at ρ = 0.25 they gained −0.0059,
−0.0046 and −0.0029.

Secondary analyses: each window alone meets the H10-H12 rules. H13's rule is met in 1-6 and 7-12 July (+0.0060 and
+0.0062) but not in 13-18 July (+0.0014, CI −0.0020 to +0.0050), where the middle third gained most. Switching adds
−0.0008 (−0.0011 to −0.0004) on top of the fixed type at ρ = 0.25, so 16% of the gain needs a state that changes (14% to
22% in the exploratory settings). Earlier hands alone keep 93% of the gain (H8's statistic on a third stake). The states
are player-like again: 69%, 77% and 73% of the variation in smoothed state probabilities lies between players, and a
state lasts a median 228 to 412 hands. The HMM alone was worse than the static model (+0.0048, CI +0.0017 to +0.0081),
H2's direction, now with an interval clear of zero.

What this changes: the reading drawn from EXP-FIXED-SHARE now rests on hands that played no part in it. Most of the
hybrid's gain is a better estimate of each player's fixed tendencies, the shared states letting what a player does in
one situation inform the others; with a tilt chosen for that job, one fixed state keeps about five sixths of the gain,
and about a sixth needs a state that changes. How much the pooling adds depends on how much history a player has, and
for the players with the longest histories it adds almost nothing at ρ = 0.5. The three stakes line up the same way: a
player's median history before the test days was 2,079 decisions at $0.10/$0.25, 1,652 at $1/$2 and 940 to 1,180 at
$0.25/$0.50, and the hybrid's gain was 0.0032, 0.0048 and 0.0082 to 0.0085, its pooling part at ρ = 0.5 −0.0006, −0.0023
and −0.0036 to −0.0057. Three stakes differ in more than history, so that is a pattern, not a test. And H13 is an
association across players, not the mechanism: long histories go with whatever else marks high-volume regulars.

## RQ3 · How quickly should a model adapt?

*Synthetic (RQ3-SYN).* The best fixed forgetting factor tracked the regime length: λ* = 0.80 (20-hand regimes), 0.90
(50), 0.95 (100), 0.97 (200), 0.99 (500), 0.995 (2,000 and no switching), as the bias-variance derivation in tutorial 07
predicts. The HMM beat the best fixed memory at every regime length.

*Real data (RQ3-REAL, H3).* Every amount of forgetting hurt, monotonically: from λ = 0.9 (0.6801) to λ = 0.998 (0.6330),
all worse than no forgetting (0.6189). Over a six-day window these players were stable.

*Exploratory (EXP-TILT, not pre-registered).* Do players change after a big result? Residual aggression (bet or raise,
minus the static model's predicted probability of doing so) in the hand after a big pot, relative to hands after a
neutral result: after losing at least 20 big blinds −0.008 (95% cluster-bootstrap CI −0.015 to −0.002; 15,763
decisions), after winning at least 20 big blinds −0.014 (CI −0.019 to −0.009; 21,373 decisions). Both kinds of big pot
are followed by slightly more cautious play than the player's own statistics predict; there is no sign of loss-specific
"tilt" towards aggression in this sample. Caveats: each hand's result is reconstructed from the actions (rake and side
pots ignored), the comparison is observational, and it was designed after the pre-registered results were known.

## RQ4 · How to avoid over-fitting small samples

*Real data (RQ4-REAL, H4).* For 300 players never seen before the test period (294,648 decisions), hierarchical shrinkage
beat raw HUD frequencies by 0.042 and finest-situation frequencies by 0.090 nats per decision. Raw finest-situation
frequencies were the worst model for new players (0.8368, worse than the population alone at 0.7914) but better than
coarse HUD statistics for regulars (0.6519 vs 0.6658): fine situations pay off only with enough data, which is what the
tree smoothing exploits.

*Synthetic (RQ4-SYN).* Learning curves on held-out stationary players: after 10-24 hands, raw finest-situation
frequencies scored 1.088, raw HUD 1.045, static κ = 8 0.920, a 7-type mixture 0.879 and the style oracle 0.866. Full
"deviation transfer" (tilting fine situations by a player's coarse deviation) over-fitted badly (1.139 with κ = 2,
0.998 with κ = 8), a failed idea kept as an option. For a 3-state truth, held-out likelihood was highest at K = 6, and
training likelihood was not monotone in K (EM local optima): hand-level states also absorb the correlation of one hand's
decisions through the shared cards (tutorial 08).

*Full information (PLU-SHOWDOWN).* In the Pluribus hands only 28% of postflop bets and raises reached showdown; the weak-
hand share among shown bets was 21.6% against 25.3% for all bets. A showdown-only 90% interval still covered each
player's true share 93% of the time, because per-player samples were small and the intervals wide; the bias would
dominate with more data.

## RQ5 · Exploitation in simulation (RQ5-SYN, H5)

Eleven profiles × 8 seeds × 3,000 hands, the same decks for every strategy. Pooled over all 88 matches (supplementary, not
pre-registered), the static exploiter earned 14.4 bb/100 more than the baseline, the HMM exploiter 12.3, the true-state
oracle 10.2, and the HMM exploiter 2.1 less than the static one. Per profile, intervals over 8 seeds were wide and only 5 of
11 were significantly positive for each exploiter. The oracle (true hidden state, true tables) not beating the model-based
exploiters shows the limit of the one-step EV rule: better beliefs do not help a decision rule that cannot use them. Every
hero won against these archetypes (the baseline from 21 to 84 bb/100), so the simulated pool is soft.

## Failed or negative results, in one place

* Shared hidden states lose to individual statistics on real players (H2), and forgetting never helped (H3). On the
  second stake the HMM alone was again no better than per-player statistics (+0.0013, CI −0.0045 to +0.0071, and
  −0.0008, CI −0.0062 to +0.0043, on its later weeks); on the third it was worse (+0.0048, CI +0.0017 to +0.0081).
* Most of the hybrid's gain does not need the state to change (H9): one fixed state per player keeps 69% of it. This
  overturned my post-hoc reading of the decomposition, and the explanation of why forgetting failed that rested on it.
* Exploitation gains in simulation were real on average but not reliable per opponent (H5a), and dynamics did not improve
  exploitation (H5b).
* Deviation transfer over-fits.
* Held-out likelihood over-states the number of behavioural styles when states are hand-level.
* The true-state oracle was not the best exploiter: the decision rule, not the beliefs, limited the gains.
* Showdown-only bluff estimates are biased low.

## Deviations from the pre-registration

1. **Statistic definitions (H1).** "Fold to flop c-bet" and "flop check-raise" became "fold to a flop bet" and "raise a
   flop bet": the situation encoding records whether the player had the initiative but not who made the bet faced or
   whether the player checked earlier in the street. Decided before H1 was run.
2. **A pipeline smoke test** on 40 warm and 40 cold players printed test-period scores before the full run (it showed
   the static model ahead). Nothing in the plan was changed afterwards; the full run used the committed grids and cohorts.
3. **Bootstrap p-values** are floored at 1/2,000 instead of printed as 0 (presentation only; verdicts unchanged).
4. **Net results per hand.** The first build of the decision tables computed each hand's net result from the source's
   `winnings` field and did not return uncalled bets. The field turned out to be missing or zero in most HandHQ hands, so
   the result is now reconstructed from the actions (Pluribus: exact finishing stacks). Only EXP-TILT uses it; the rebuilt
   tables were verified identical to the original ones in every other column, row by row (`scripts/compare_processed.py`).
5. **Logistic regression** ran with max_iter = 1000 instead of the default 300 (convergence), set before the full run.
6. **H6 cohorts.** The replication plan sampled 600 HMM training players; only 355 met its rule on the thinner stake (the
   33 warm players and 322 others with ≥ 200 training hands), so all 355 were used. The warm cohort was all 33 eligible
   players, which the plan specified for the case of fewer than 300.
7. **H6 analysis script.** Written after the replication data were downloaded and built (only the build's counts of
   files, hands and decisions and the files' date range had been looked at) and before any model was fitted on them.
   The script as first run, and its output, are commit `151a1c1`.
8. **H6 post-hoc checks.** The per-player sign test, the leave-one-player-out range and the decomposition (also added to
   EXP-HYBRID) were written after the H6 result was known (commit `0baaca8`). The re-run at that commit reproduced the
   first run's ρ grid, comparisons and state tables byte for byte.
9. **H7-H9.** None. The record was produced by the plan's commit (`088d119`) with unmodified code; the output as first
   run is commit `53374a0`. The thresholds were set with the 1-6 July reference values in view, as the plan records.
10. **H10-H13.** None. The record was produced by the plan's commit (`4e55018`) with unmodified code, and every window
    was computed by that commit; the output as first run is commit `db95365`. Before the test only the build's counts
    (files, hands, decisions, dates) were looked at. The thresholds were set with the exploratory values and the 7-18 July
    reference values in view, as the plan records.

## Reproducibility

`python scripts/reproduce.py` re-runs every study. A full re-run (synthetic, exploitation, Pluribus, real data,
exploratory, export) reproduced every pre-registered score, selection and verdict exactly. Two non-determinisms were found
and fixed: the H1 split-half draws depended on the order in which DuckDB returned rows (individual reliabilities moved
by about 0.01; the verdict and the share of cells within ±0.10 were unchanged), now fixed with an ORDER BY and re-run;
and RQ5's raw match table was written in completion order (now sorted; aggregates were identical).

The H6 replication alone: `python -m mindreader.datasets.phh_build --source handhq50`, then
`python -m mindreader.experiments.replication_hybrid` (about 3 minutes); `scripts/reproduce.py` runs it as its
`replication` step. The H7-H9 test: `python -m mindreader.experiments.replication_decomposition` (about 3 minutes;
`--check` re-runs 1-6 July and compares every number with the H6 record), the `decomposition` step of
`scripts/reproduce.py`. The exploratory EXP-FIXED-SHARE: `python -m mindreader.experiments.exploratory_fixed_share`
(about 50 minutes in one process; its six parts can run side by side with `--part`, and `--summarise` rebuilds the record
from the cached parts after checking each part's commit stamp), the `fixedshare` step. The H10-H13 test:
`python -m mindreader.datasets.phh_build --source handhq200`, then `python -m mindreader.experiments.replication_fixed_type`
(about 7 minutes; `--check` first re-runs $0.25/$0.50 7-18 July and compares 18 numbers with REP-DECOMP-50NL and
EXP-FIXED-SHARE; `--window W1 W2 W3` computes windows in separate processes), the `fixedtype` step.
