# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia import NDArray, xp
from dalia.configs.likelihood_config import WeibullBaselineConfig
from dalia.likelihoods.survival_baselines.baseline import SurvivalBaseline
from dalia.prior_hyperparameters import build_prior_hyperparameters


class WeibullBaseline(SurvivalBaseline):
    """Weibull baseline hazard h0(t) = alpha * t^(alpha - 1), so that H0(t) = t^alpha.

    Notes
    -----
    alpha > 0 is the shape: the hazard decreases in time for alpha < 1, is
    constant for alpha = 1 (the exponential model) and increases for alpha > 1.
    With the linear predictor, h(t | eta) = alpha * t^(alpha - 1) * exp(eta).
    This is the parametrisation of R-INLA's ``weibullsurv`` likelihood with
    ``variant = 0`` [4]_, and the Weibull model of [1]_.

    alpha is the single hyperparameter of the baseline. It is passed on the
    external scale (theta[0] = alpha). Its prior is whatever prior config the
    user sets in ph_alpha; the baseline does not depend on the prior type. The
    prior is a prior on alpha itself, and it also sets the scale the optimiser
    works on (its rescale_hyperparameters_to_internal). Keeping alpha positive
    is up to that choice: gamma and inverse_gamma work on log(alpha), while a
    gaussian prior works on alpha itself, so the optimiser can reach
    alpha <= 0, where the likelihood is undefined.

    The times have to be of order 1, e.g. years rather than days. The latent
    mode moves with alpha by about -alpha * log(t), so for times far from 1 a
    change of alpha moves the intercept a long way, and DALIA's inner iteration
    fails with errors such as "Inner iteration did not converge" or "Matrix is
    not positive definite". Rescale the times in that case, e.g. divide them by
    their median. Dividing t by c shifts the intercept by alpha * log(c), so the
    prior of the intercept is not invariant to the rescaling. R-INLA gives the
    same advice for ``weibullsurv`` [4]_.

    References
    ----------
    .. [1] S. Martino, R. Akerkar and H. Rue (2011). Approximate Bayesian
       inference for survival models. Scandinavian Journal of Statistics 38(3),
       514-528.
    .. [2] J. van Niekerk, H. Bakka and H. Rue (2021). A principled
       distance-based prior for the shape of the Weibull model. Statistics &
       Probability Letters 174, 109098.
    .. [3] D. Alvares, J. van Niekerk, E. T. Krainski, H. Rue and D. Rustand
       (2024). Bayesian survival analysis with INLA. Statistics in Medicine.
       doi:10.1002/sim.10160.
    .. [4] R-INLA, documentation of the ``weibull`` and ``weibullsurv``
       likelihoods, ``inla.doc("weibullsurv")``.
    .. [5] J. D. Kalbfleisch and R. L. Prentice (2002). The Statistical
       Analysis of Failure Time Data, 2nd edition. Wiley. Chapter 2.
    """

    def __init__(self, config: WeibullBaselineConfig) -> None:
        """Initializes the Weibull baseline and the prior of alpha."""
        super().__init__(config)

        self.prior_hyperparameters = [build_prior_hyperparameters(config.ph_alpha)]

    def log_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        alpha = theta[0]

        return xp.log(alpha) + (alpha - 1.0) * xp.log(t)

    def cumulative_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        alpha = theta[0]

        return t**alpha
