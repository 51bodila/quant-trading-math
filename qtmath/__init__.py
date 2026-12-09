"""qtmath: the math behind quant trading bots.

10 levels, 50 formulas, each one a small tested function you can drop into any
trading system. Only numpy and scipy are needed.

    import qtmath as qm
    qm.kelly_fraction(p=0.55, b=1.0)        # 0.10
    qm.black_scholes_call(S=100, K=100, r=0.05, sigma=0.2, T=1)   # 10.45
    qm.sharpe_t_stat(0.2, 36)               # 1.2

Every level is also available as a submodule:
probability, statistics, linear_algebra, optimization, time_series,
stochastic, derivatives, risk, microstructure, research.
"""

from . import level01_probability as probability
from . import level02_statistics as statistics
from . import level03_linear_algebra as linear_algebra
from . import level04_calculus_optimization as optimization
from . import level05_time_series as time_series
from . import level06_stochastic_calculus as stochastic
from . import level07_derivatives as derivatives
from . import level08_portfolio_risk as risk
from . import level09_microstructure as microstructure
from . import level10_research_ml as research

# The functions most trading systems reach for first.
from .level01_probability import bayes_posterior, poisson_pmf
from .level02_statistics import sharpe_t_stat, prob_at_least_one_false_win, ols_beta
from .level03_linear_algebra import portfolio_volatility, min_variance_weights, shrink_covariance
from .level04_calculus_optimization import mean_variance_weights, volatility_drag_growth
from .level05_time_series import log_returns, annualize_vol, half_life, garch_forecast
from .level06_stochastic_calculus import simulate_gbm, gamblers_ruin_win_probability
from .level07_derivatives import black_scholes_call, black_scholes_put, delta, gamma, vega, implied_vol
from .level08_portfolio_risk import (
    sharpe_ratio,
    annualize_sharpe,
    kelly_bet_fraction,
    parametric_var,
    parametric_es,
    max_drawdown,
)
from .level09_microstructure import spread_bps, book_imbalance, sqrt_impact, implementation_shortfall

kelly_fraction = kelly_bet_fraction
"""Alias of :func:`kelly_bet_fraction`: f* = (b*p - q) / b."""

__version__ = "1.0.0"
