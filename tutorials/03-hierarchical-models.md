# 03 · Hierarchical models: borrowing strength across players and situations

Two facts drive everything here. Most opponents are seen for few hands (median 49 hands in the HandHQ sample), and the
interesting situations are rare (a river check-raise happens a few times per thousand hands). Raw frequencies are
therefore mostly noise. A hierarchical model lets every estimate lean on something better informed: a new player on
the player pool, a rare situation on its parent situation.

## Empirical Bayes for one statistic

Model: player i has its own rate p_i ~ Beta(a, b) (the pool), and k_i | p_i ~ Bin(n_i, p_i). Integrating p_i out,
each player's count follows a Beta-Binomial distribution, so the pool's (a, b) can be estimated from all players at
once by maximising Σ_i log BetaBin(k_i | n_i, a, b) (Minka's fixed point, tutorial 02, `EmpiricalBayesBeta`). A
method-of-moments start uses Var(f_i) = μ(1 − μ)[ρ + (1 − ρ)/n_i] with ρ = 1/(a + b + 1), the intra-class correlation.

Each player's posterior mean is then (a + k_i)/(a + b + n_i): shrinkage towards the pool by the factor (a + b)/(a + b + n_i).

## How many hands until a statistic means something?

Take two disjoint samples of n opportunities from each player, with frequencies f₁ and f₂. Across players,

    Cov(f₁, f₂) = Var(p) = μ(1 − μ)/(a + b + 1)
    Var(f) = Var(p) + E[p(1 − p)]/n = μ(1 − μ)/(a + b + 1) · (1 + (a + b)/n)

(the second line uses E[p(1 − p)] = μ(1 − μ)(a + b)/(a + b + 1) for a Beta). The correlation, the **split-half
reliability**, is therefore

    ρ(n) = Cov/Var = n / (n + a + b).

The prior strength n* = a + b is exactly the sample size at which a player's own frequency becomes half signal: the
"stabilisation point" of sports analytics, here derived rather than estimated by trial and error.

**Tested on real data (H1, pre-registered).** Priors were fitted on 1-3 July HandHQ players; reliability was measured
on other days' players by random split halves. The prediction n/(n + n*) was within ±0.10 of the observed reliability
in 92% of 24 (statistic, n) cells; the pre-registered bar was 80% (RQ1-REAL). Fitted n*:

| statistic | n* (opportunities) |
|---|---|
| VPIP | 9.5 |
| flop c-bet | 10.8 |
| fold to a 3-bet | 11.1 |
| river bet when checked to | 11.7 |
| PFR | 20.9 |
| fold to a flop bet | 24.3 |
| raise a flop bet | 33.8 |
| 3-bet vs an open | 46.6 |

Read: at 25NL in 2009, players differ so much in how many hands they play that ten hands already carry half the
information about VPIP, while 3-bet frequency needs about 47 opportunities, which takes several hundred hands.

## Situations within situations: smoothing over a tree

The observation model (tutorial 08) has a tree of situations: family → street → pressure → position/players →
texture/depth. A leaf such as *facing a large flop bet, in position, heads-up, on a wet board, deep* is rare. With n_c
the action counts in cell c **including all its descendants**, the smoothed distribution is defined top-down:

    θ_root = (n_root + κ₀ · base) / (N_root + κ₀)
    θ_c    = (n_c + κ θ_parent(c)) / (N_c + κ)

This is the posterior mean of Dirichlet(κ θ_parent) after the cell's counts: a tree of Dirichlet-Multinomial models in
which each parent's estimate is plugged in as the child's prior mean (`smooth_tree`). It is an empirical-Bayes
approximation to the fully hierarchical model: plugging in point estimates ignores the parent's own uncertainty, so
intervals are slightly too narrow when the parent is poorly estimated.

## The per-player model used in the studies

`PlayerContextModel` stacks the two hierarchies: at every cell of a decision's path the player's counts are shrunk
towards the *population's* distribution at that cell, with strength κ (selected on validation: κ = 8 on real data).

A natural extension that failed: **deviation transfer**. The idea was to tilt the population prior at a fine cell by
the player's deviation one level up (m_c ∝ θ_pop(c) · θ_p(parent)/θ_pop(parent)), so that a player who folds a lot to flop
bets is expected to fold a lot to big flop bets before any big-bet data exists. It over-fits badly. On held-out simulated
players, after 10-24 hands, full transfer with κ = 2 scored 1.139 nats per decision against 0.920 for plain shrinkage
(κ = 8) and 0.914 for the population alone; even with κ = 8 transfer lost (0.998), and it was still behind after 250+
hands (RQ4-SYN learning curves; the option survives as `transfer=ρ`, default 0).

The same curves show the value of a *type* prior when the pool really consists of a few styles: a 7-type mixture
scored 0.879 after 10-24 hands, close to the oracle that knows each player's true style (0.866).

## Limits

* A single Beta prior per statistic assumes a unimodal pool. A pool of distinct types (nits and maniacs) is
  multimodal and a single prior over-shrinks outliers; the latent-type mixture of tutorial 06 handles that.
* Shrinking towards the pool is only as good as the pool's representativeness. A new player at a different stake gets
  the wrong prior.
