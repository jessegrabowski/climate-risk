"""
Draws from the priors of the three models, by hand in numpy, checked against PyMC's own prior draws by ``checks``.

Priors (all as in the model code):
    country effect   loc ~ Normal(mu, sd), scale ~ Gamma(2, 1), offset ~ zero-sum Normal(0, 1)
    slopes           Normal(0, 1) per standardised covariate
    year effect      sd ~ HalfNormal(0.3), steps ~ Normal(0, 1), a random walk that starts at 0
    counts           psi ~ Beta(1, 1) (share that is negative binomial), alpha ~ Gamma(2, 1)
    size             sigma ~ HalfNormal(1), spread slope ~ Normal(0, 0.2), skew ~ Normal(0, 3) truncated above -0.5

``loc`` prior defaults to Normal(0, 1); a proposal changes it through ``loc_mu`` and ``loc_sd``.
"""

import numpy as np

from scipy.stats import truncnorm

SKEW_BELOW = -0.5


def zero_sum(rng: np.random.Generator, draws: int, size: int) -> np.ndarray:
    raw = rng.standard_normal((draws, size))
    return raw - raw.mean(axis=1, keepdims=True)


def hierarchy(
    rng: np.random.Generator,
    draws: int,
    countries: int,
    years: int,
    features: int,
    loc_mu=0.0,
    loc_sd=1.0,
    year_sd_scale=0.3,
    beta_sd=1.0,
    scale_rate=1.0,
) -> dict:
    loc = rng.normal(loc_mu, loc_sd, draws)
    scale = rng.gamma(2.0, 1.0 / scale_rate, draws)
    sd = np.abs(rng.normal(0.0, year_sd_scale, draws))
    steps = sd[:, None] * rng.standard_normal((draws, years - 1))
    return {
        "country_effect": loc[:, None] + scale[:, None] * zero_sum(rng, draws, countries),
        "country_effect_loc": loc,
        "country_effect_scale": scale,
        "year_effect": np.concatenate([np.zeros((draws, 1)), np.cumsum(steps, axis=1)], axis=1),
        "year_effect_sd": sd,
        "beta": beta_sd * rng.standard_normal((draws, features)),
    }


def counts_prior(rng, draws, design, alpha_rate=1.0, **kw) -> dict:
    out = hierarchy(rng, draws, len(design.isos), len(design.years), design.X.shape[1], **kw)
    out["psi"] = rng.beta(1.0, 1.0, draws)
    out["alpha"] = rng.gamma(2.0, 1.0 / alpha_rate, draws)
    return out


def size_prior(rng, draws, design, sigma_scale=1.0, slope_sd=0.2, **kw) -> dict:
    out = hierarchy(rng, draws, len(design.isos), len(design.years), design.X.shape[1], **kw)
    out["sigma"] = np.abs(rng.normal(0.0, sigma_scale, draws))
    out["spread_slope"] = rng.normal(0.0, slope_sd, draws)
    out["skew"] = truncnorm.rvs(-np.inf, (SKEW_BELOW - 0.0) / 3.0, loc=0.0, scale=3.0, size=draws, random_state=rng)
    return out


def chance_prior(rng, draws, design, **kw) -> dict:
    """Logistic chance model: the same effects, no extra scale parameters."""
    return hierarchy(rng, draws, len(design.isos), len(design.years), design.X.shape[1], **kw)
