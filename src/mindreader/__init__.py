"""Poker Opponent Mind Reader: Bayesian and hidden-Markov opponent modelling.

Subpackages
-----------
bayes      conjugate Beta-Binomial and Dirichlet-Multinomial models, special functions, hierarchical priors
hmm        hidden Markov models: forward/backward, Viterbi, Baum-Welch, online filtering, contextual emissions
poker      cards, a NumPy hand evaluator, situation (context) encoding, hand-history model and importers
sim        synthetic opponents with latent behavioural states, a heads-up table engine, fast sequence sampler
models     predictive opponent models evaluated decision by decision (population, static, forgetting, HMM, logistic)
decision   baseline and exploitative decision rules, an analytic river game
experiments reproducible studies for the five research questions and the real-data checks
"""
from .version import __version__, MODEL_VERSION

__all__ = ["__version__", "MODEL_VERSION"]
