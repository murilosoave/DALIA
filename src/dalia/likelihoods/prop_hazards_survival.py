# Copyright 2024-2025 DALIA authors. All rights reserved.

from pathlib import Path

import numpy as np

from dalia import ArrayLike, NDArray, sp, xp
from dalia.configs.likelihood_config import PropHazardsSurvivalLikelihoodConfig
from dalia.core.likelihood import Likelihood
from dalia.core.prior_hyperparameters import PriorHyperparameters
from dalia.likelihoods.survival_baselines import BASELINES, SurvivalBaseline
from dalia.utils import get_host


class PropHazardsSurvivalLikelihood(Likelihood):
    """Proportional hazards survival likelihood with right censoring.

    Notes
    -----
    The hazard of observation i is h(t | eta_i) = h0(t) * exp(eta_i), where the
    baseline hazard h0 is given by a SurvivalBaseline. The observations are the
    times y = t and the event indicator delta (1 if the event was observed at
    t_i, 0 if the observation was right censored at t_i). With H0 the cumulative
    baseline hazard:

    log p(t_i, delta_i | eta_i) = delta_i * (log h0(t_i) + eta_i) - H0(t_i) * exp(eta_i)
    d/d eta_i                   = delta_i - H0(t_i) * exp(eta_i)
    d^2/d eta_i^2               = -H0(t_i) * exp(eta_i)

    The times are the observation vector y of the model. The event indicator is
    loaded from the likelihood's own input directory, unless it is given to the
    constructor.

    The hyperparameters of the baseline (e.g. the Weibull shape) are the
    hyperparameters of the likelihood, and their priors come from the baseline.
    """

    def __init__(
        self,
        n_observations: int,
        config: PropHazardsSurvivalLikelihoodConfig,
        event: NDArray | None = None,
    ) -> None:
        """Initializes the proportional hazards survival likelihood.

        The event indicator is read from the file of the config, unless event
        is given.
        """
        super().__init__(n_observations, config)

        # Load the event indicator
        if event is None:
            event = np.load(Path(config.input_dir).joinpath(config.event))
        event = np.asarray(get_host(event)).ravel().astype(float)

        if event.shape[0] != n_observations:
            raise ValueError(
                f"event file has {event.shape[0]} entries, expected {n_observations}"
            )
        if not np.all((event == 0) | (event == 1)):
            raise ValueError("event indicator must contain only 0 and 1")

        self.event: NDArray = xp.asarray(event)
        self._observed: NDArray = self.event == 1

        self.baseline: SurvivalBaseline = BASELINES[config.baseline.type](
            config.baseline
        )
        self.prior_hyperparameters: list[PriorHyperparameters] = (
            self.baseline.prior_hyperparameters
        )

        self._times_checked: bool = False

    def evaluate_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> float:
        """Evaluate the log-likelihood, summed over the observations.

        Parameters
        ----------
        eta : NDArray
            Vector of the linear predictor.
        y : NDArray
            Vector of the survival times.
        kwargs :
            theta : NDArray
                Hyperparameters of the baseline hazard. Optional.

        Returns
        -------
        likelihood : float
            Log-likelihood.
        """
        self._check_times(y)
        theta = self._get_theta(kwargs)

        # log h0 only enters for observed events. It is selected with a mask
        # rather than multiplied by delta, so that an infinite log hazard at a
        # censored time cannot produce 0 * inf.
        log_hazard = self.baseline.log_hazard(y, theta)
        cumulative_hazard = self.baseline.cumulative_hazard(y, theta)

        likelihood: float = (
            xp.dot(self.event, eta)
            + xp.sum(log_hazard[self._observed])
            - xp.sum(cumulative_hazard * xp.exp(eta))
        )

        return likelihood

    def evaluate_gradient_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> NDArray:
        """Evaluate the gradient of the log-likelihood wrt eta.

        Parameters
        ----------
        eta : NDArray
            Vector of the linear predictor.
        y : NDArray
            Vector of the survival times.
        kwargs :
            theta : NDArray
                Hyperparameters of the baseline hazard. Optional.

        Returns
        -------
        gradient_likelihood : NDArray
            Gradient of the log-likelihood.
        """
        self._check_times(y)
        theta = self._get_theta(kwargs)

        gradient_likelihood: NDArray = self.event - self.baseline.cumulative_hazard(
            y, theta
        ) * xp.exp(eta)

        return gradient_likelihood

    def evaluate_hessian_likelihood(
        self,
        **kwargs,
    ) -> ArrayLike:
        """Evaluate the Hessian of the log-likelihood wrt eta.

        Parameters
        ----------
        kwargs :
            eta : NDArray
                Vector of the linear predictor.
            y : NDArray
                Vector of the survival times.
            theta : NDArray
                Hyperparameters of the baseline hazard. Optional.

        Returns
        -------
        hessian_likelihood : ArrayLike
            Hessian of the log-likelihood (diagonal).
        """
        eta: NDArray = kwargs.get("eta")
        y: NDArray = kwargs.get("y")
        if y is None:
            raise ValueError(
                "prop_hazards_survival needs y (the survival times) to evaluate "
                "the Hessian"
            )
        self._check_times(y)
        theta = self._get_theta(kwargs)

        hessian_likelihood: ArrayLike = -1.0 * sp.sparse.diags(
            self.baseline.cumulative_hazard(y, theta) * xp.exp(eta)
        )

        return hessian_likelihood

    def _get_theta(self, kwargs: dict) -> NDArray:
        """Return the baseline hyperparameters, empty if none were passed."""
        theta = kwargs.get("theta")
        if theta is None:
            theta = xp.array([])

        return theta

    def _check_times(self, y: NDArray) -> None:
        """Check, once, that the survival times are finite and positive."""
        if self._times_checked:
            return

        if not bool(xp.all(xp.isfinite(y) & (y > 0))):
            raise ValueError("survival times must be finite and strictly positive")

        self._times_checked = True
