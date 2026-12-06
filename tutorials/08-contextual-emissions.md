# 08 · The poker observation model: actions in situations

A raise is not a raise. Raising first in from the button, raising a river bet and check-raising a dry flop carry
different information, and pooling them into one "aggression" statistic mixes up the player with the spots they
happened to be in. This tutorial builds the emission model the HMM and the static models share.

## Actions and decision families

Six symbols: fold, check, call, bet small (≤ 60% of the pot), bet large, raise. Which ones are legal depends on the
**decision family**:

| family | situation | legal |
|---|---|---|
| PRE_UNRAISED | preflop, nobody has raised | fold, call (limp), raise |
| PRE_OPTION | big blind in an unraised pot | check, raise |
| PRE_FACING_RAISE | preflop facing a raise | fold, call, raise |
| POST_UNOPENED | flop/turn/river, no bet yet | check, bet small, bet large |
| POST_FACING | facing a bet or raise | fold, call, raise |

## The situation tree

Each decision gets a path from coarse to fine, built by the shared replay engine from the betting state:

    family → street → pressure → position × players → texture × depth
    e.g. POST_FACING | flop | bet_large | IP/hu | wet/spr2-6

*Pressure* is first-in vs limped and the raise level preflop; whether the player had the initiative (c-bet spot)
postflop; for a bet faced, bet vs raise and the **price** of calling, to_call/(pot + to_call): a ⅓-pot bet costs 0.20,
½-pot 0.25, ¾-pot 0.30, pot 0.33, twice pot 0.40. *Texture* is dry / wet / paired / monotone; *depth* is the effective
stack in big blinds preflop and the stack-to-pot ratio after the flop. On the real data this produces 1,576 distinct
leaves; smoothing along the tree (tutorial 03) keeps rare leaves usable.

## Hand-level hidden states

A player does not change personality mid-hand, so the state is held fixed within a hand and the emission of hand h is
the product over its decisions d:

    log b_h(s) = Σ_{d ∈ h} log θ[s, c_d, a_d]   (+ Σ_{d shown at showdown} log φ[s, g(a_d), strength_d])

Forward-backward runs over hands with these summed log-likelihoods.

**Showdown evidence.** When cards are shown, each decision's hand strength (made-hand percentile against random
holdings: weak < 0.45 ≤ medium < 0.80 ≤ strong) is extra evidence through φ[s, action group, bucket]. This is what lets
the model tell a bluff-heavy state from a value-heavy one: their action frequencies can be similar while their hands
differ.

## What the conditional-independence assumption costs

Given the state, the model treats a hand's decisions as independent. They are not: the same private cards drive the
flop bet and the turn bet. Two measurable consequences:

1. **More states than personalities.** For simulated opponents with exactly three styles, held-out likelihood was
   highest at K = 6 (RQ4-SYN). Hand-level states also absorb the strong-hand/weak-hand correlation within a hand.
2. **Beating the card-blind oracle.** The "state oracle" knows the true style but predicts each decision from the
   style's average table. The HMM updates its belief within the hand after the first action (a bet makes a strong-hand
   reading more likely), so it can predict later decisions of the same hand better than that oracle; in RQ3-SYN it did
   for regimes of 500 hands or longer (and in RQ4-SYN the 7-type mixture matched the oracle after 250 hands).

## Selection in the showdown evidence

Strength is observed only for hands that reach showdown, and the model treats unshown hands as missing at random. They
are not missing at random: bets that win uncontested are disproportionately bluffs. On the Pluribus hands, where every
card is known, 28% of postflop bets and raises reached showdown, the bluff share among shown bets was 21.6% against
25.3% for all bets, and a showdown-only 90% interval still covered each player's true share 93% of the time because the
per-player samples were small and the intervals wide (PLU-SHOWDOWN). With much larger samples the bias would dominate.

## Real players: shared states vs individual statistics

The pre-registered real-data test (H2) compared the HMM (shared states learned from 600 players) with per-player
hierarchical statistics. The static model won by 0.011 nats per decision on the test days (RQ2-REAL). With hundreds to
thousands of hands per player, a player's own statistics beat a handful of shared archetypes: real players form a
continuum, not six types. An exploratory hybrid in which the HMM's states *tilt each player's own statistics*
(E ∝ p_static · (θ_s/θ_pop)^ρ) improved on the static model by 0.003 nats per decision (EXP-HYBRID). It was chosen
after the pre-registered results were known, so it was tested again under its own pre-registration on a stake the
project had never touched, PokerStars $0.25/$0.50, and held: 0.0085 better (95% CI 0.0055 to 0.0116, 33 players;
REP-HYBRID-50NL). Restricting what informs the state shows where the gain comes from, and a third pre-registered test
on that stake's later weeks checked it (REP-DECOMP-50NL): 94% of the gain survives when only the player's earlier hands
inform the state, so it is not the cards of the current hand; and 69% survives with one fixed state per player, so most
of it is the shared states pooling what a player does across situations, a better estimate of their fixed tendencies.
Letting the state change adds the remaining third. At $0.10/$0.25 one fixed state had kept only 18%; an exploratory
follow-up (EXP-FIXED-SHARE, after the test) found the pooling part small there, not the switching part large. Those
players have longer histories, and keeping 40% of their hands raises the share to 70%; probably a long history already
holds more of a player's fixed deviation, though that was not tested directly. And ρ = 0.5 was chosen for the switching
model: chosen on validation for the fixed type it is 0.25, and one fixed state then keeps 78% to 86% of the gain at both
stakes. A fourth pre-registered test, on a third stake ($1/$2) downloaded only after its plan was published, confirmed
both readings (REP-FIXED-200NL): the hybrid beat the static model by 0.0048 nats per decision (225 players); with
ρ = 0.25 fixed in advance, one fixed state kept 84% of that gain (95% CI 79% to 90%) and predicted better than with
ρ = 0.5; and the players with the longest histories gained least from the pooling.
