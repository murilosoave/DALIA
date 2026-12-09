# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia import NDArray, xp
from dalia.likelihoods.survival_baselines.baseline import SurvivalBaseline


class ExponentialBaseline(SurvivalBaseline):
    """Constant baseline hazard h0(t) = 1, so that H0(t) = t.

    The rate of the exponential distribution is carried entirely by the linear
    predictor: T | eta ~ Exp(rate = exp(eta)). No hyperparameters.
    """

    def log_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        return xp.zeros_like(t, dtype=float)

    def cumulative_hazard(self, t: NDArray, theta: NDArray) -> NDArray:
        return t
