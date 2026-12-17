# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia.configs.priorhyperparameters_config import (
    BetaPriorHyperparametersConfig,
    GammaPriorHyperparametersConfig,
    GaussianMVNPriorHyperparametersConfig,
    GaussianPriorHyperparametersConfig,
    InverseGammaPriorHyperparametersConfig,
    PenalizedComplexityPriorHyperparametersConfig,
    PriorHyperparametersConfig,
)
from dalia.core.prior_hyperparameters import PriorHyperparameters
from dalia.prior_hyperparameters.gaussian import GaussianPriorHyperparameters
from dalia.prior_hyperparameters.gaussian_mvn import GaussianMVNPriorHyperparameters
from dalia.prior_hyperparameters.penalized_complexity import (
    PenalizedComplexityPriorHyperparameters,
)
from dalia.prior_hyperparameters.beta import BetaPriorHyperparameters
from dalia.prior_hyperparameters.gamma import GammaPriorHyperparameters
from dalia.prior_hyperparameters.inverse_gamma import InverseGammaPriorHyperparameters

# Prior config class -> prior class. A new prior type is registered here, next
# to its entry in priorhyperparameters_config.parse_config.
PRIOR_HYPERPARAMETERS: dict[
    type[PriorHyperparametersConfig], type[PriorHyperparameters]
] = {
    GaussianPriorHyperparametersConfig: GaussianPriorHyperparameters,
    GaussianMVNPriorHyperparametersConfig: GaussianMVNPriorHyperparameters,
    PenalizedComplexityPriorHyperparametersConfig: PenalizedComplexityPriorHyperparameters,
    BetaPriorHyperparametersConfig: BetaPriorHyperparameters,
    GammaPriorHyperparametersConfig: GammaPriorHyperparameters,
    InverseGammaPriorHyperparametersConfig: InverseGammaPriorHyperparameters,
}


def build_prior_hyperparameters(
    config: PriorHyperparametersConfig, **kwargs
) -> PriorHyperparameters:
    """Build the prior object that belongs to a prior config.

    Keyword arguments are forwarded to the prior class (the penalized
    complexity prior takes hyperparameter_type).
    """
    prior_class = PRIOR_HYPERPARAMETERS.get(type(config))
    if prior_class is None:
        raise ValueError(
            f"No prior hyperparameters class for config: {type(config).__name__}"
        )
    return prior_class(config=config, **kwargs)


__all__ = [
    "PRIOR_HYPERPARAMETERS",
    "build_prior_hyperparameters",
    "GaussianPriorHyperparameters",
    "GaussianMVNPriorHyperparameters",
    "PenalizedComplexityPriorHyperparameters",
    "BetaPriorHyperparameters",
    "GammaPriorHyperparameters",
    "InverseGammaPriorHyperparameters",
]
