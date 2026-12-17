# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia.likelihoods.survival_baselines.baseline import SurvivalBaseline
from dalia.likelihoods.survival_baselines.exponential import ExponentialBaseline
from dalia.likelihoods.survival_baselines.gompertz import GompertzBaseline
from dalia.likelihoods.survival_baselines.weibull import WeibullBaseline

# Baseline type (as in the config) -> baseline class. A new baseline needs an
# entry here and one in dalia.configs.likelihood_config.BASELINE_CONFIGS.
BASELINES: dict[str, type[SurvivalBaseline]] = {
    "exponential": ExponentialBaseline,
    "weibull": WeibullBaseline,
    "gompertz": GompertzBaseline,
}

__all__ = [
    "BASELINES",
    "SurvivalBaseline",
    "ExponentialBaseline",
    "GompertzBaseline",
    "WeibullBaseline",
]
