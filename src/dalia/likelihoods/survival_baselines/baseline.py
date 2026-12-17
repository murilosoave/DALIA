# Copyright 2024-2025 DALIA authors. All rights reserved.

from abc import ABC, abstractmethod

from dalia import NDArray
from dalia.configs.likelihood_config import SurvivalBaselineConfig
from dalia.core.prior_hyperparameters import PriorHyperparameters


class SurvivalBaseline(ABC):
    """Abstract baseline hazard h0(t) of a proportional hazards survival model.

    The hazard of an observation with linear predictor eta is
    h(t) = h0(t) * exp(eta). A baseline only has to provide log h0(t) and the
    cumulative baseline hazard H0(t) = int_0^t h0(u) du.

    A baseline with hyperparameters sets prior_hyperparameters to one prior per
    hyperparameter, in the order of its config's read_hyperparameters().
    """

    def __init__(self, config: SurvivalBaselineConfig) -> None:
        """Initializes the baseline hazard."""
        self.config = config
        self.prior_hyperparameters: list[PriorHyperparameters] = []

    @abstractmethod
    def log_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        """Evaluate the log baseline hazard log h0(t).

        Parameters
        ----------
        t : NDArray
            Vector of the survival times.
        theta : NDArray
            Hyperparameters of the baseline, on the external scale. Empty if
            the baseline has none.

        Returns
        -------
        log_hazard : NDArray
            log h0(t), same shape as t.
        """
        pass

    @abstractmethod
    def cumulative_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        """Evaluate the cumulative baseline hazard H0(t).

        Parameters
        ----------
        t : NDArray
            Vector of the survival times.
        theta : NDArray
            Hyperparameters of the baseline, on the external scale. Empty if
            the baseline has none.

        Returns
        -------
        cumulative_hazard : NDArray
            H0(t), same shape as t.
        """
        pass
