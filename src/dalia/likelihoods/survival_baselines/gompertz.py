# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia import NDArray, xp
from dalia.configs.likelihood_config import GompertzBaselineConfig
from dalia.likelihoods.survival_baselines.baseline import SurvivalBaseline
from dalia.prior_hyperparameters import build_prior_hyperparameters

# alpha = exp(THETA_SCALE * theta). R-INLA's constant, there "to avoid numerical
# instabilities in the optimization": a small change of alpha changes the
# likelihood a lot.
THETA_SCALE: float = 0.1


class GompertzBaseline(SurvivalBaseline):
    """Gompertz baseline hazard h0(t) = exp(alpha * t), so that H0(t) = (exp(alpha * t) - 1) / alpha.

    Notes
    -----
    alpha > 0 is the shape: the hazard increases exponentially in time, and
    alpha -> 0 is the exponential model. With the linear predictor,
    h(t | eta) = mu * exp(alpha * t) with mu = exp(eta), which gives the
    density

    f(t) = mu * exp(alpha * t - (mu / alpha) * (exp(alpha * t) - 1)).

    This is the parametrisation of R-INLA's ``gompertz`` and ``gompertzsurv``
    likelihoods [1]_.

    The single hyperparameter of the baseline is theta, with

    alpha = exp(0.1 * theta),

    which is R-INLA's internal hyperparameter of these likelihoods. It is
    passed as is (theta[0] = theta, not alpha), so results["theta"] holds
    R-INLA's theta and alpha is recovered as exp(0.1 * theta). Its prior is
    whatever prior config the user sets in ph_theta, and it is a prior on
    theta. With a gaussian prior, which works on theta itself, the objective is
    the one of R-INLA with ``prior = "normal"``; R-INLA's default is mean 0 and
    precision 1, with initial value theta = -10. A prior that rescales theta
    (gamma, inverse_gamma, beta) restricts theta to its own support, e.g.
    theta > 0, that is alpha > 1.

    The times have to be of order 1, e.g. years rather than days: the hazard
    grows like exp(alpha * t), which overflows for large alpha * t. Dividing t
    by c turns alpha into alpha * c and shifts the intercept by log(c), so the
    priors of theta and of the intercept are not invariant to the rescaling.

    References
    ----------
    .. [1] R-INLA, documentation of the ``gompertz`` and ``gompertzsurv``
       likelihoods, ``inla.doc("gompertz")``.
    .. [2] S. Martino, R. Akerkar and H. Rue (2011). Approximate Bayesian
       inference for survival models. Scandinavian Journal of Statistics 38(3),
       514-528.
    .. [3] J. D. Kalbfleisch and R. L. Prentice (2002). The Statistical
       Analysis of Failure Time Data, 2nd edition. Wiley. Chapter 2.
    """

    def __init__(self, config: GompertzBaselineConfig) -> None:
        """Initializes the Gompertz baseline and the prior of theta."""
        super().__init__(config)

        self.prior_hyperparameters = [build_prior_hyperparameters(config.ph_theta)]

    def log_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        alpha = xp.exp(THETA_SCALE * theta[0])

        return alpha * t

    def cumulative_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        alpha = xp.exp(THETA_SCALE * theta[0])

        # expm1 keeps the limit H0(t) -> t as alpha -> 0.
        return xp.expm1(alpha * t) / alpha
